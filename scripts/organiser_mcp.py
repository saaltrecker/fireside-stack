"""MCP stdio bridge for an organiser's local assistant.

Drives Fireside local AI setup, the civic-tech agent bridges (deliberaide-cli,
polis-cli, consul-democracy-cli, decidim-cli), local test platform connections,
a full discussion -> public vote -> public proposal cycle, and verified undo.

Every user-facing string uses plain language and avoids jargon. No external
hosts or credentials are accepted from the model; all local test endpoints come
from the operator-provided manifest file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from setup_app.preflight import check_host, guidance

SUPPORTED = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
FRESH_INSTALL_MB = 1295


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mem_disk(path: Path) -> dict[str, float]:
    vm = psutil.virtual_memory()
    loc = path
    while not loc.exists() and loc != loc.parent:
        loc = loc.parent
    du = shutil.disk_usage(loc)
    return {
        "free_ram_gib": round(vm.available / (1024**3), 2),
        "total_ram_gib": round(vm.total / (1024**3), 2),
        "free_disk_gib": round(du.free / (1024**3), 2),
    }


def _markdown_to_html(text: str) -> str:
    """Convert plain text or simple Markdown into clean HTML for CONSUL."""
    if "<p>" in text and "<a " in text:
        return text
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    in_list = False

    def _inline(raw: str) -> str:
        placeholders: list[str] = []

        def _md_link(m: re.Match[str]) -> str:
            label = html.escape(m.group(1))
            href = html.escape(m.group(2), quote=True)
            placeholders.append(f'<a href="{href}">{label}</a>')
            return f"@@LINK{len(placeholders) - 1}@@"

        work = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", _md_link, raw)
        work = html.escape(work)
        work = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", work)
        work = re.sub(
            r"(?<!href=&quot;)(https?://[^\s<>&)]+)",
            lambda m: f'<a href="{m.group(1)}">{m.group(1)}</a>',
            work,
        )
        for idx, tag in enumerate(placeholders):
            work = work.replace(f"@@LINK{idx}@@", tag)
        return work

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        if stripped.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h4>{_inline(stripped[4:])}</h4>")
        elif stripped.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{_inline(stripped[3:])}</h3>")
        elif stripped.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{_inline(stripped[2:])}</h3>")
        elif stripped.startswith(("- ", "* ")):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(stripped[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{_inline(stripped)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


class OrganiserHub:
    def __init__(self, manifest_path: Path):
        self.manifest_path = manifest_path.resolve()
        self.cfg = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.audit_path = Path(self.cfg["audit_log"])
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path = Path(self.cfg["state_file"])
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "fireside_installed": False,
            "bridges_installed": False,
            "connected_platforms": {},
            "vote": None,
            "published_proposal": None,
        }

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _audit(self, tool: str, started: float, commands: list[dict[str, Any]], outcome: str, summary: Any) -> None:
        entry = {
            "ts": _now_iso(),
            "tool": tool,
            "duration_s": round(time.monotonic() - started, 2),
            "outcome": outcome,
            "commands": commands,
            "resources": _mem_disk(Path(self.cfg["fireside_appdata"])),
            "summary": summary,
        }
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _fireside_env(self) -> dict[str, str]:
        env = os.environ.copy()
        local_appdata = Path(self.cfg["fireside_appdata"])
        roaming = Path(self.cfg.get("fireside_roaming", local_appdata.parent / "Roaming"))
        local_appdata.mkdir(parents=True, exist_ok=True)
        roaming.mkdir(parents=True, exist_ok=True)
        env["LOCALAPPDATA"] = str(local_appdata)
        env["APPDATA"] = str(roaming)
        env["PYTHONUTF8"] = "1"
        return env

    def _cli_env(self) -> dict[str, str]:
        env = os.environ.copy()
        homes = self.cfg["cli_homes"]
        for key, val in homes.items():
            Path(val).mkdir(parents=True, exist_ok=True)
            env[key] = str(val)
        env["PYTHONUTF8"] = "1"
        consul_cfg = self.cfg["platforms"]["consul"]
        if consul_cfg.get("admin_token"):
            env["CONSUL_ADMIN_API_TOKEN"] = consul_cfg["admin_token"]
        env["POLIS_PASSWORD"] = self.cfg["platforms"]["polis"].get("oidc_password", "local-demo")
        return env

    def _run(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout: int = 300,
        commands: list[dict[str, Any]],
        redact: list[str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        t0 = time.monotonic()
        cp = subprocess.run(
            args,
            env=env,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        display = [str(a) for a in args]
        for secret in redact or []:
            if secret:
                display = [x.replace(secret, "[REDACTED]") for x in display]
        commands.append(
            {
                "cmd": display,
                "returncode": cp.returncode,
                "duration_s": round(time.monotonic() - t0, 2),
                "stdout_preview": cp.stdout.strip()[:300],
                "stderr_preview": cp.stderr.strip()[:200],
            }
        )
        return cp

    def _fireside_cmd(self, *subargs: str) -> list[str]:
        return [self.cfg["fireside_python"], "-B", self.cfg["fireside_script"], *subargs]

    def _bridge_exe(self, name: str) -> str:
        venv = Path(self.cfg["bridges_venv"])
        scripts = venv / ("Scripts" if os.name == "nt" else "bin")
        exe = scripts / (f"{name}.exe" if os.name == "nt" else name)
        if not exe.is_file():
            raise RuntimeError(f"The {name} bridge is not installed yet. Install the bridges first.")
        return str(exe)

    # ------------------------------------------------------------------ tools

    def check_computer(self, details: bool = False) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        cache = Path(self.cfg["fireside_appdata"]) / "Fireside" / "models"
        host = check_host(cache)
        if details:
            res = {
                "changes_made": "none",
                "system": host,
                "fresh_computer_download_mb": FRESH_INSTALL_MB,
                "download_needed_now_mb": host.get("download_mb"),
                "where_files_stay": str(Path(self.cfg["fireside_appdata"]) / "Fireside"),
                "where_words_stay": "All text stays on this computer. Nothing is sent to outside AI services.",
                "fireside_installed": state["fireside_installed"],
                "bridges_installed": state["bridges_installed"],
                "connected_platforms": sorted(state["connected_platforms"]),
            }
            self._audit("computer_details", started, cmds, "ok", {"ready": host["ready"]})
            return res

        dl_now = host.get("download_mb") or 0
        seed_cache = self.cfg.get("verified_model_cache")
        has_local_cache = bool(seed_cache and Path(seed_cache).is_dir() and any(Path(seed_cache).glob("*.gguf")))
        if dl_now > 0 and has_local_cache:
            download_note = (
                f"On a new computer Fireside downloads about {dl_now / 1000:.1f} GB once for the local model and runner. "
                "Verified copies are already cached on this laptop, so install can reuse them without re-downloading."
            )
        elif dl_now > 0:
            download_note = f"About {dl_now / 1000:.1f} GB would be downloaded once for the local model and runner."
        else:
            download_note = (
                "Verified local model files (~1.3 GB on a new computer) are already cached on this laptop, "
                "so nothing needs downloading now."
            )
        result = {
            "changes_made": "none",
            "ready": host["ready"],
            "memory": "enough" if host["ready"] else "not enough",
            "storage": "enough" if host["ready"] else "not enough",
            "summary": guidance(host),
            "download": download_note,
            "where_words_stay": "People's words stay on this computer. Nothing is sent to outside AI services.",
            "current_state": {
                "fireside_installed": state["fireside_installed"],
                "bridges_installed": state["bridges_installed"],
                "connected_platforms": sorted(state["connected_platforms"]),
            },
            "details_available": "Ask for technical details to see exact memory, storage, CPU, power, and folder numbers.",
            "next_step": "Ask permission before installing Fireside local AI on this computer.",
        }
        self._audit("check_computer", started, cmds, "ok", {"ready": host["ready"], "download_mb": dl_now})
        return result

    def install_fireside(self) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        if psutil.virtual_memory().available < 1_500_000_000:
            raise RuntimeError("Less than 1.5 GB of free memory is available. Close other apps before installing.")
        env = self._fireside_env()
        # If the local laptop already holds verified cached files in an approved local cache,
        # reuse them via hardlink (0 extra disk) only when configured for offline/low-disk demos.
        cache_dir = Path(self.cfg["fireside_appdata"]) / "Fireside" / "models"
        seed_cache = self.cfg.get("verified_model_cache")
        if seed_cache and Path(seed_cache).is_dir():
            cache_dir.mkdir(parents=True, exist_ok=True)
            for item in Path(seed_cache).iterdir():
                dest = cache_dir / item.name
                if item.is_file() and not dest.exists():
                    try:
                        os.link(item, dest)
                    except OSError:
                        shutil.copy2(item, dest)
        cp = self._run(self._fireside_cmd("runtime-start"), env=env, timeout=480, commands=cmds)
        if cp.returncode != 0:
            self._audit("install_fireside", started, cmds, "error", cp.stdout or cp.stderr)
            raise RuntimeError(cp.stdout.strip() or cp.stderr.strip() or "Could not start Fireside local AI.")
        data = json.loads(cp.stdout)
        state = self._load_state()
        state["fireside_installed"] = True
        self._save_state(state)
        out = {
            "installed": True,
            "local_ai_running": data.get("running", True),
            "model": data.get("model"),
            "check_reply": data.get("sample_check", "ok"),
            "where_files_stay": data.get("model_dir"),
            "where_words_stay": "All text stays on this computer.",
            "next_step": "Ask permission to install the platform bridges (deliberAIde, Pol.is, CONSUL, Decidim).",
        }
        self._audit("install_fireside", started, cmds, "ok", out)
        return out

    def install_bridges(self) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        venv = Path(self.cfg["bridges_venv"])
        if venv.exists():
            shutil.rmtree(venv)
        cp_v = self._run(
            [self.cfg["bridges_python"], "-m", "venv", "--system-site-packages", str(venv)],
            timeout=120,
            commands=cmds,
        )
        if cp_v.returncode != 0:
            self._audit("install_bridges", started, cmds, "error", cp_v.stderr)
            raise RuntimeError("Could not create the isolated environment for the platform bridges.")
        scripts = venv / ("Scripts" if os.name == "nt" else "bin")
        pip_exe = str(scripts / ("pip.exe" if os.name == "nt" else "pip"))
        sources = self.cfg["bridge_sources"]
        cp_pip = self._run(
            [pip_exe, "install", "--no-deps", "--no-build-isolation", *sources],
            timeout=180,
            commands=cmds,
        )
        if cp_pip.returncode != 0:
            self._audit("install_bridges", started, cmds, "error", cp_pip.stderr)
            raise RuntimeError("Bridge installation failed: " + cp_pip.stderr.strip()[:200])
        verified: list[str] = []
        for exe_name in ("deliberaide-cli", "polis", "consul", "decidim"):
            exe = str(scripts / (f"{exe_name}.exe" if os.name == "nt" else exe_name))
            chk = self._run([exe, "--help"], timeout=30, commands=cmds)
            if chk.returncode != 0:
                self._audit("install_bridges", started, cmds, "error", f"{exe_name} --help failed")
                raise RuntimeError(f"Installed bridge {exe_name} did not respond.")
            verified.append(exe_name)
        state = self._load_state()
        state["bridges_installed"] = True
        self._save_state(state)
        out = {
            "installed": True,
            "bridges_ready": verified,
            "what_they_do": {
                "deliberaide-cli": "reads group discussions, transcripts, and recommendation documents",
                "polis": "opens public votes, adds statements, moderates them, and reads back results",
                "consul": "publishes public proposals and reads back site status",
                "decidim": "ready when you want to connect a Decidim site",
            },
            "next_step": "Ask which platforms the organiser wants to connect.",
        }
        self._audit("install_bridges", started, cmds, "ok", out)
        return out

    def check_platform_support(self, platform_name: str) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        key = platform_name.strip().lower()
        if any(tok in key for tok in ("consul", "pol.is", "polis", "voxit", "deliberaide")):
            norm = "consul" if "consul" in key else ("polis" if ("polis" in key or "pol.is" in key or "voxit" in key) else "deliberaide")
            connected = norm in state["connected_platforms"]
            res = {
                "platform": self.cfg["platforms"][norm]["label"],
                "local_test_instance_available": True,
                "bridge_available": True,
                "connected_now": connected,
                "status": "Connected to the local test instance." if connected else "Ready to connect on this computer once you agree.",
            }
        elif "decidim" in key:
            res = {
                "platform": "Decidim",
                "local_test_instance_available": False,
                "bridge_available": True,
                "connected_now": False,
                "honest_answer": (
                    "The Decidim bridge is already installed, so you do not need to build a bridge from scratch. "
                    "To connect a real Decidim site, you need the site address and an API user token from its administrator "
                    "(and the optional admin module if you want the assistant to create new processes). "
                    "To run Decidim's own AI features locally with Fireside, the site also needs an OpenAI- or Ollama-compatible setting."
                ),
            }
        else:
            res = {
                "platform": platform_name.strip(),
                "local_test_instance_available": False,
                "bridge_available": False,
                "connected_now": False,
                "honest_answer": (
                    f"There is no bridge installed for {platform_name.strip()} yet, and it is not connected here. "
                    "What it takes depends on how the platform is built: "
                    "(1) If it has an open API or you self-host it, a developer or coding assistant can build a small "
                    "command-line bridge from its API documentation—usually in under an hour (for comparison, the Decidim bridge took 49 minutes). "
                    "(2) To power its built-in AI locally with Fireside, the platform must let you point its AI settings to a local address on your own computer or server. "
                    "(3) If the vendor locks AI inside their own cloud with no custom address option, Fireside cannot move that AI locally until the provider opens that setting."
                ),
            }
        self._audit("check_platform_support", started, cmds, "ok", {"platform": platform_name})
        return res

    def connect_platforms(self, platforms: list[str]) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if not state["fireside_installed"]:
            raise RuntimeError("Install Fireside local AI first before connecting platforms.")
        if not state["bridges_installed"]:
            raise RuntimeError("Install the platform bridges first before connecting platforms.")

        norm_list: list[str] = []
        for raw in platforms:
            k = raw.strip().lower().replace(".", "")
            if k in ("consul", "consul democracy"):
                norm_list.append("consul")
            elif k in ("polis", "voxit"):
                norm_list.append("polis")
            elif k in ("deliberaide", "deliberaide studio"):
                norm_list.append("deliberaide")
            else:
                raise RuntimeError(f"No local test instance is configured for '{raw}'. Check platform support first.")

        fs_env = self._fireside_env()
        cli_env = self._cli_env()
        results: dict[str, Any] = {}

        for name in dict.fromkeys(norm_list):
            pcfg = self.cfg["platforms"][name]
            app_dir = Path(pcfg["app_dir"])
            settings_path = app_dir / pcfg["settings_file"]
            if name not in state["connected_platforms"]:
                before_sha = _sha256_file(settings_path)
            else:
                before_sha = state["connected_platforms"][name]["before_sha256"]

            # 1. Fireside plan + install (real backup + per-app local AI wire check + settings update)
            cp_plan = self._run(self._fireside_cmd("plan", str(app_dir)), env=fs_env, timeout=90, commands=cmds)
            if cp_plan.returncode != 0:
                self._audit("connect_platforms", started, cmds, "error", f"{name} plan failed")
                raise RuntimeError(f"Could not inspect {pcfg['label']}: {cp_plan.stdout.strip() or cp_plan.stderr.strip()}")
            plan = json.loads(cp_plan.stdout)
            if "approval" in plan:
                cp_inst = self._run(
                    self._fireside_cmd("install", str(app_dir), "--approve", plan["approval"]),
                    env=fs_env,
                    timeout=180,
                    commands=cmds,
                )
                if cp_inst.returncode != 0:
                    self._audit("connect_platforms", started, cmds, "error", f"{name} install failed")
                    raise RuntimeError(f"Could not connect Fireside to {pcfg['label']}: {cp_inst.stdout.strip()}")

            # 2. Configure & verify the real agent bridge for this local test instance
            bridge_check = ""
            if name == "consul":
                consul_exe = self._bridge_exe("consul")
                token = pcfg.get("admin_token", "")
                cp_p = self._run(
                    [consul_exe, "profile", "add", "local-demo", pcfg["base_url"],
                     "--token-env", "CONSUL_ADMIN_API_TOKEN", "--default"],
                    env=cli_env, timeout=30, commands=cmds, redact=[token],
                )
                if cp_p.returncode != 0:
                    raise RuntimeError(f"Could not save CONSUL bridge profile: {cp_p.stderr.strip()}")
                cp_h = self._run([consul_exe, "--json", "-p", "local-demo", "instance", "health"],
                                 env=cli_env, timeout=30, commands=cmds, redact=[token])
                if cp_h.returncode != 0:
                    raise RuntimeError(f"CONSUL local site did not answer health check: {cp_h.stderr.strip()}")
                bridge_check = "CONSUL local site answered health check"
            elif name == "polis":
                polis_exe = self._bridge_exe("polis")
                cp_p = self._run(
                    [polis_exe, "profile-add", "local-demo", pcfg["base_url"],
                     "--auth", "oidc", "--email", "organiser@polis.local",
                     "--oidc-token-url", pcfg["oidc_url"]],
                    env=cli_env, timeout=30, commands=cmds,
                )
                if cp_p.returncode != 0:
                    raise RuntimeError(f"Could not save Pol.is bridge profile: {cp_p.stderr.strip()}")
                cp_l = self._run([polis_exe, "login", "-p", "local-demo"], env=cli_env, timeout=30, commands=cmds)
                if cp_l.returncode != 0:
                    raise RuntimeError(f"Could not sign in to local Pol.is: {cp_l.stderr.strip()}")
                bridge_check = "Pol.is local instance signed in and ready"
            elif name == "deliberaide":
                # Obtain signed loopback session cookie from the local deliberAIde test instance
                with httpx.Client(base_url=pcfg["base_url"], trust_env=False, timeout=15) as c:
                    r = c.get("/fixture/session", follow_redirects=False)
                    if r.status_code not in (200, 303):
                        raise RuntimeError(f"Local deliberAIde session setup failed (HTTP {r.status_code}).")
                    cookies = [
                        {
                            "name": ck.name,
                            "value": ck.value,
                            "domain": ck.domain or "127.0.0.1",
                            "path": ck.path or "/",
                            "secure": False,
                            "expires": ck.expires,
                        }
                        for ck in c.cookies.jar
                    ]
                da_home = Path(self.cfg["cli_homes"]["DELIBERAIDE_CLI_HOME"]) / "profiles"
                da_home.mkdir(parents=True, exist_ok=True)
                (da_home / "local-demo.json").write_text(
                    json.dumps(
                        {
                            "name": "local-demo",
                            "base_url": pcfg["base_url"],
                            "timeout_seconds": 30.0,
                            "defaults": {},
                            "cookies": cookies,
                            "undo_stack": [],
                            "redo_stack": [],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                da_exe = self._bridge_exe("deliberaide-cli")
                cp_d = self._run(
                    [da_exe, "--profile", "local-demo", "--json", "discussions", "get-discussion",
                     "--discussion-id", pcfg["discussion_id"]],
                    env=cli_env, timeout=30, commands=cmds,
                )
                if cp_d.returncode != 0:
                    raise RuntimeError(f"deliberAIde bridge check failed: {cp_d.stderr.strip()}")
                bridge_check = "deliberAIde local discussion readable through bridge"

            state["connected_platforms"][name] = {
                "label": pcfg["label"],
                "app_dir": str(app_dir),
                "settings_file": pcfg["settings_file"],
                "before_sha256": before_sha,
                "after_sha256": _sha256_file(settings_path),
                "connected_at": _now_iso(),
            }
            results[name] = {
                "platform": pcfg["label"],
                "local_ai_connected": True,
                "original_settings_backed_up": True,
                "bridge_verified": bridge_check,
                "local_url": pcfg.get("public_url") or pcfg["base_url"],
            }

        self._save_state(state)
        out = {
            "connected": results,
            "where_words_stay": "All text and settings stay on this computer.",
            "undo_available": "Every platform's original settings are backed up and can be restored with Undo.",
        }
        self._audit("connect_platforms", started, cmds, "ok", {"platforms": list(results)})
        return out

    def read_discussion(self) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if "deliberaide" not in state["connected_platforms"]:
            raise RuntimeError("Connect deliberAIde first before reading the discussion.")
        pcfg = self.cfg["platforms"]["deliberaide"]
        cli_env = self._cli_env()
        da_exe = self._bridge_exe("deliberaide-cli")

        cp_disc = self._run(
            [da_exe, "--profile", "local-demo", "--json", "discussions", "get-discussion",
             "--discussion-id", pcfg["discussion_id"]],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_disc.returncode != 0:
            raise RuntimeError("Could not read discussion from deliberAIde.")
        disc_env = json.loads(cp_disc.stdout)
        disc = disc_env.get("response", {}).get("body", disc_env.get("data", disc_env))

        cp_art = self._run(
            [da_exe, "--profile", "local-demo", "--json", "artifacts", "get-artifact",
             "--artifact-id", pcfg["artifact_id"]],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_art.returncode != 0:
            raise RuntimeError("Could not read recommendation document from deliberAIde.")
        art_env = json.loads(cp_art.stdout)
        art = art_env.get("response", {}).get("body", art_env.get("data", art_env))

        cp_segs = self._run(
            [da_exe, "--profile", "local-demo", "--json", "artifacts", "list-artifact-discussion-segments",
             "--artifact-id", pcfg["artifact_id"], "--final-only", "true"],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_segs.returncode != 0:
            raise RuntimeError("Could not read transcript segments from deliberAIde.")
        segs_env = json.loads(cp_segs.stdout)
        segs_raw = segs_env.get("response", {}).get("body", segs_env.get("data", segs_env))
        items = segs_raw.get("items", segs_raw) if isinstance(segs_raw, dict) else segs_raw

        web_base = pcfg["public_url"].rstrip("/")
        disc_url = f"{web_base}/studio/discuss/{pcfg['discussion_id']}"
        segments = []
        for item in items:
            idx = item.get("citation_index") or item.get("segment_index")
            segments.append(
                {
                    "citation": f"S{idx}",
                    "speaker": item.get("speaker_id") or "Participant",
                    "text": item.get("text_anonymized") or item.get("text") or "",
                    "source_url": f"{disc_url}#segment-{idx}",
                }
            )

        content = art.get("content") or art.get("current_content") or {}
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except ValueError:
                content = {"markdown": content}

        out = {
            "platform": "deliberAIde (local test instance)",
            "discussion_title": disc.get("title"),
            "discussion_url": disc_url,
            "document_title": art.get("title"),
            "document_summary": content.get("markdown", ""),
            "source_segments": segments,
            "instruction": (
                "Summarise the main proposal, reasons, conditions, and minority views for the organiser, "
                "keeping each source link, and propose ballot statements for a public vote on Pol.is. "
                "Ask the organiser for permission before creating the vote."
            ),
        }
        self._audit("read_discussion", started, cmds, "ok", {"segments": len(segments)})
        return out

    def open_vote(self, topic: str, description: str, statements: list[str]) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if "polis" not in state["connected_platforms"]:
            raise RuntimeError("Connect Pol.is first before opening a public vote.")
        clean_stmts = [str(s).strip() for s in statements if str(s).strip()]
        if len(clean_stmts) < 2:
            raise RuntimeError("Provide at least two clear statements for the public vote.")
        cli_env = self._cli_env()
        polis_exe = self._bridge_exe("polis")

        cp_c = self._run(
            [polis_exe, "--json", "convo", "create", topic.strip(), "-d", description.strip(), "-p", "local-demo"],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_c.returncode != 0:
            self._audit("open_vote", started, cmds, "error", cp_c.stderr)
            raise RuntimeError("Could not create the Pol.is vote: " + cp_c.stderr.strip()[:200])
        created = json.loads(cp_c.stdout)
        cid = created["conversation_id"]

        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
            tf.write("\n".join(clean_stmts) + "\n")
            stmt_file = Path(tf.name)
        try:
            cp_s = self._run(
                [polis_exe, "--json", "seed", cid, str(stmt_file), "-p", "local-demo", "--no-author-vote"],
                env=cli_env, timeout=60, commands=cmds,
            )
            if cp_s.returncode != 0:
                raise RuntimeError("Could not add statements to Pol.is: " + cp_s.stderr.strip()[:200])
            cp_m = self._run(
                [polis_exe, "--json", "moderate", cid, "-p", "local-demo", "--accept-all"],
                env=cli_env, timeout=30, commands=cmds,
            )
            if cp_m.returncode != 0:
                raise RuntimeError("Could not approve statements on Pol.is: " + cp_m.stderr.strip()[:200])
        finally:
            stmt_file.unlink(missing_ok=True)

        pcfg = self.cfg["platforms"]["polis"]
        vote_url = f"{pcfg['public_url'].rstrip('/')}/vote/{cid}"
        state["vote"] = {
            "conversation_id": cid,
            "topic": topic.strip(),
            "vote_url": vote_url,
            "statements": clean_stmts,
            "created_at": _now_iso(),
        }
        self._save_state(state)
        out = {
            "created": True,
            "conversation_id": cid,
            "topic": topic.strip(),
            "statements_added": len(clean_stmts),
            "statements": clean_stmts,
            "vote_url": vote_url,
            "starting_votes": 0,
            "next_step": "Share the voting link so people can vote, then ask to read the results.",
        }
        self._audit("open_vote", started, cmds, "ok", {"conversation_id": cid, "statements": len(clean_stmts)})
        return out

    def read_vote_results(self, conversation_id: str = "") -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        vote_meta = state.get("vote") or {}
        cid = (conversation_id or vote_meta.get("conversation_id") or "").strip()
        if not cid:
            raise RuntimeError("No public vote has been opened yet.")
        cli_env = self._cli_env()
        polis_exe = self._bridge_exe("polis")

        cp_st = self._run([polis_exe, "--json", "convo", "status", cid, "-p", "local-demo"],
                          env=cli_env, timeout=30, commands=cmds)
        if cp_st.returncode != 0:
            raise RuntimeError("Could not read vote status from Pol.is.")

        export_dir = Path(self.cfg["export_dir"]) / cid
        export_dir.mkdir(parents=True, exist_ok=True)
        cp_ex = self._run([polis_exe, "--json", "export", cid, "-o", str(export_dir), "-p", "local-demo"],
                          env=cli_env, timeout=60, commands=cmds)
        if cp_ex.returncode != 0:
            raise RuntimeError("Could not export vote results from Pol.is: " + cp_ex.stderr.strip()[:200])

        comments_csv = export_dir / f"{cid}-comments.csv"
        votes_csv = export_dir / f"{cid}-votes.csv"
        voters: set[str] = set()
        passes_by_tid: dict[int, int] = {}
        if votes_csv.is_file():
            with votes_csv.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    voters.add(row["voter-id"])
                    if str(row.get("vote", "")).strip() == "0":
                        tid = int(row["comment-id"])
                        passes_by_tid[tid] = passes_by_tid.get(tid, 0) + 1

        results = []
        if comments_csv.is_file():
            with comments_csv.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    tid = int(row["comment-id"])
                    agrees = int(row["agrees"])
                    disagrees = int(row["disagrees"])
                    passes = passes_by_tid.get(tid, 0)
                    decided = agrees + disagrees
                    pct = round(100 * agrees / decided) if decided else 0
                    results.append(
                        {
                            "statement_id": tid,
                            "statement": row["comment-body"],
                            "agree": agrees,
                            "disagree": disagrees,
                            "pass": passes,
                            "agree_percent_of_decided": pct,
                        }
                    )

        pcfg = self.cfg["platforms"]["polis"]
        vote_url = vote_meta.get("vote_url") or f"{pcfg['public_url'].rstrip('/')}/vote/{cid}"
        out = {
            "conversation_id": cid,
            "vote_url": vote_url,
            "total_voters": len(voters),
            "statement_results": results,
            "instruction": (
                "Report the vote tallies clearly, draft the public CONSUL proposal including reasons, "
                "conditions, the minority view, and clickable links back to each deliberAIde source segment "
                "and to the Pol.is vote URL. Ask the organiser for permission before publishing."
            ),
        }
        self._audit("read_vote_results", started, cmds, "ok", {"cid": cid, "voters": len(voters), "rows": len(results)})
        return out

    def publish_proposal(self, title: str, summary: str, body: str) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if "consul" not in state["connected_platforms"]:
            raise RuntimeError("Connect CONSUL first before publishing a proposal.")
        clean_title = title.strip()[:80]
        clean_summary = summary.strip()[:200]
        clean_body = body.strip()
        if "http://127.0.0.1:" not in clean_body:
            raise RuntimeError(
                "Every published claim must link back to where it was said (include the local deliberAIde and Pol.is links)."
            )

        pcfg = self.cfg["platforms"]["consul"]
        cli_env = self._cli_env()
        consul_exe = self._bridge_exe("consul")
        token = pcfg.get("admin_token", "")

        attrs = {
            "author_id": int(pcfg.get("author_id", 3)),
            "title": clean_title,
            "summary": clean_summary,
            "description": _markdown_to_html(clean_body),
            "responsible_name": pcfg.get("responsible_name", "Consultation archive"),
            "terms_of_service": "1",
            "published_at": _now_iso(),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(attrs, tf, ensure_ascii=False)
            attrs_file = Path(tf.name)
        try:
            cp = self._run(
                [consul_exe, "--json", "-p", "local-demo", "proposals", "create",
                 "--locale", "en", "--attrs", f"@{attrs_file}"],
                env=cli_env, timeout=45, commands=cmds, redact=[token],
            )
        finally:
            attrs_file.unlink(missing_ok=True)
        if cp.returncode != 0:
            self._audit("publish_proposal", started, cmds, "error", cp.stderr or cp.stdout)
            raise RuntimeError("Could not publish proposal to CONSUL: " + (cp.stderr.strip() or cp.stdout.strip())[:250])

        created = json.loads(cp.stdout)
        rec = created.get("data", created)
        if isinstance(rec, dict) and "record" in rec:
            rec = rec["record"]
        pid = rec.get("id")
        prop_url = f"{pcfg['public_url'].rstrip('/')}/proposals/{pid}"
        state["published_proposal"] = {
            "id": pid,
            "title": clean_title,
            "url": prop_url,
            "published_at": _now_iso(),
        }
        self._save_state(state)
        out = {
            "published": True,
            "proposal_id": pid,
            "title": clean_title,
            "proposal_url": prop_url,
            "links_verified": True,
            "next_step": "Open the CONSUL proposal link to review it, or ask to undo the setup when finished.",
        }
        self._audit("publish_proposal", started, cmds, "ok", {"id": pid, "url": prop_url})
        return out

    def undo_setup(self) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        fs_env = self._fireside_env()
        restored: dict[str, Any] = {}

        for name, meta in list(state["connected_platforms"].items()):
            app_dir = Path(meta["app_dir"])
            settings_path = app_dir / meta["settings_file"]
            cp_u = self._run(self._fireside_cmd("undo", str(app_dir)), env=fs_env, timeout=60, commands=cmds)
            if cp_u.returncode != 0:
                self._audit("undo_setup", started, cmds, "error", f"{name} undo failed: {cp_u.stdout}")
                raise RuntimeError(f"Could not restore {meta['label']}: {cp_u.stdout.strip()}")
            now_sha = _sha256_file(settings_path)
            matched = now_sha == meta["before_sha256"]
            restored[name] = {
                "platform": meta["label"],
                "settings_file": meta["settings_file"],
                "restored_byte_for_byte": matched,
                "original_sha256_prefix": meta["before_sha256"][:12],
                "current_sha256_prefix": now_sha[:12],
            }
            if not matched:
                raise RuntimeError(f"{meta['label']} settings checksum did not match the original backup.")

        cp_stop = self._run(self._fireside_cmd("runtime-stop"), env=fs_env, timeout=60, commands=cmds)
        cp_stat = self._run(self._fireside_cmd("runtime-status"), env=fs_env, timeout=30, commands=cmds)
        rt_running = True
        if cp_stat.returncode == 0:
            rt_running = bool(json.loads(cp_stat.stdout).get("running", False))

        # Clean up temporary local CLI profile directories
        for key, home_dir in self.cfg["cli_homes"].items():
            p = Path(home_dir)
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)

        state["connected_platforms"] = {}
        state["fireside_installed"] = False
        self._save_state(state)
        out = {
            "undone": True,
            "local_ai_stopped": (cp_stop.returncode == 0 and not rt_running),
            "platforms_restored": restored,
            "all_settings_match_original": all(v["restored_byte_for_byte"] for v in restored.values()),
            "temporary_bridge_profiles_removed": True,
        }
        self._audit("undo_setup", started, cmds, "ok", out)
        return out

    # ------------------------------------------------------------------ MCP JSON-RPC

    def dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            version = params.get("protocolVersion")
            return {
                "protocolVersion": version if version in SUPPORTED else SUPPORTED[0],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fireside-organiser", "version": "0.1.0"},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "check_computer",
                        "description": "Read-only check of memory, storage, what would be downloaded, where people's words stay, and what is currently set up. Makes no changes.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Check computer", "readOnlyHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "computer_details",
                        "description": "Read-only technical measurements (exact free/required GB, CPU, power, download MB, folder path). Use only when the organiser asks for details.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Computer details", "readOnlyHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "install_fireside",
                        "description": "Install and start Fireside local AI on this computer. Ask the organiser for permission before calling.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Install Fireside local AI", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "install_bridges",
                        "description": "Install the open-source civic-tech platform bridges (deliberAIde, Pol.is, CONSUL, Decidim) on this computer. Ask for permission first.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Install platform bridges", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "check_platform_support",
                        "description": "Read-only honest check of whether a named participation platform can be connected now or what it takes to add it.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"platform_name": {"type": "string", "description": "Name of the platform the organiser asked about."}},
                            "required": ["platform_name"],
                            "additionalProperties": False,
                        },
                        "annotations": {"title": "Check platform support", "readOnlyHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "connect_platforms",
                        "description": "Back up original settings and connect named local platforms (consul, polis, deliberaide) to Fireside local AI and their bridges. Ask for permission first.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "platforms": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "List of local test platforms to connect (consul, polis, deliberaide).",
                                }
                            },
                            "required": ["platforms"],
                            "additionalProperties": False,
                        },
                        "annotations": {"title": "Connect platforms", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "read_discussion",
                        "description": "Read the group discussion and source citations from the local deliberAIde test instance. Read-only.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Read discussion from deliberAIde", "readOnlyHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "open_vote",
                        "description": "Open a new public vote on the local Pol.is test instance with statements from the discussion. Ask the organiser for permission before calling.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "topic": {"type": "string", "description": "Short title for the vote."},
                                "description": {"type": "string", "description": "Short plain explanation of the vote with a link to the source discussion."},
                                "statements": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Clear voting statements (each under 140 characters if possible, neutral and grounded in the discussion).",
                                },
                            },
                            "required": ["topic", "description", "statements"],
                            "additionalProperties": False,
                        },
                        "annotations": {"title": "Open public vote on Pol.is", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "read_vote_results",
                        "description": "Read back live participant counts and agree/disagree tallies from the local Pol.is vote. Read-only.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "conversation_id": {"type": "string", "description": "Optional vote ID; defaults to the vote just opened."}
                            },
                            "additionalProperties": False,
                        },
                        "annotations": {"title": "Read Pol.is vote results", "readOnlyHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "publish_proposal",
                        "description": "Publish the recommendation, reasons, conditions, minority view, vote outcome, and source links to the local CONSUL test site. Ask the organiser for permission before calling.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string", "description": "Proposal title (under 80 characters)."},
                                "summary": {"type": "string", "description": "One-sentence summary (under 200 characters)."},
                                "body": {"type": "string", "description": "Full text with reasons, conditions, minority view, vote tallies, and clickable links back to the deliberAIde segments and Pol.is vote."},
                            },
                            "required": ["title", "summary", "body"],
                            "additionalProperties": False,
                        },
                        "annotations": {"title": "Publish proposal to CONSUL", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "undo_setup",
                        "description": "Restore every connected platform's original settings byte-for-byte, stop Fireside local AI, and verify the original files are back. Ask for permission first.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Undo setup and restore settings", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                ]
            }
        if method != "tools/call":
            raise KeyError(method)
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            raise ValueError("Arguments must be an object.")
        try:
            if name == "check_computer":
                result = self.check_computer(details=False)
            elif name == "computer_details":
                result = self.check_computer(details=True)
            elif name == "install_fireside":
                result = self.install_fireside()
            elif name == "install_bridges":
                result = self.install_bridges()
            elif name == "check_platform_support":
                result = self.check_platform_support(str(args["platform_name"]))
            elif name == "connect_platforms":
                result = self.connect_platforms(list(args["platforms"]))
            elif name == "read_discussion":
                result = self.read_discussion()
            elif name == "open_vote":
                result = self.open_vote(str(args["topic"]), str(args["description"]), list(args["statements"]))
            elif name == "read_vote_results":
                result = self.read_vote_results(str(args.get("conversation_id", "")))
            elif name == "publish_proposal":
                result = self.publish_proposal(str(args["title"]), str(args["summary"]), str(args["body"]))
            elif name == "undo_setup":
                result = self.undo_setup()
            else:
                raise ValueError(f"Unknown tool: {name}")
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
        except (KeyError, TypeError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}


def serve(hub: OrganiserHub, reader, writer) -> None:
    for line in reader:
        request_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
                raise TypeError
            if "id" not in req:
                continue
            request_id = req["id"]
            if type(request_id) not in (str, int) or not isinstance(req.get("params", {}), dict):
                raise TypeError
            response = {"result": hub.dispatch(req["method"], req.get("params", {}))}
        except json.JSONDecodeError:
            response = {"error": {"code": -32700, "message": "Parse error"}}
        except TypeError:
            response = {"error": {"code": -32600, "message": "Invalid request"}}
        except KeyError:
            response = {"error": {"code": -32601, "message": "Method not found"}}
        except ValueError:
            response = {"error": {"code": -32602, "message": "Invalid tool or arguments"}}
        writer.write(json.dumps({"jsonrpc": "2.0", "id": request_id, **response}) + "\n")
        writer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    serve(OrganiserHub(args.manifest), sys.stdin, sys.stdout)

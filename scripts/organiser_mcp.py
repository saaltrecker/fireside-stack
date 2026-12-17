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
from setup_app.runtime import MODEL, native_runtime, verified, SetupError

SUPPORTED = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
PRIVACY_NOTE = (
    "Fireside runs its model on this computer. Your assistant and each site have their own settings. "
    "Check those before using private discussions."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _connected(state: dict[str, Any], site: str) -> bool:
    record = state["connected_platforms"].get(site)
    return bool(record and record.get("bridge_verified", True))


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
        temp = self.state_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temp, self.state_path)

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
        seed = self.cfg.get("verified_model_cache")
        # A filename alone is not proof of a usable download. Check both the
        # native runtime and weights, without writing to either cache.
        missing = fresh_mb = None
        try:
            assets = (native_runtime(), MODEL)
            fresh_mb = (sum(a.size for a in assets) + 999_999) // 1_000_000
            missing = sum(a.size for a in assets if not verified(cache / a.name, a)
                          and not (seed and verified(Path(seed) / a.name, a)))
        except (SetupError, OSError):
            pass
        host = check_host(cache, verified_missing_bytes=missing)
        if details:
            res = {
                "changes_made": "none",
                "system": host,
                "fresh_computer_download_mb": fresh_mb,
                "model": "Qwen3.5 2B",
                "download_needed_now_mb": host.get("download_mb"),
                "where_files_stay": "Your local Fireside folder",
                "where_words_stay": PRIVACY_NOTE,
                "fireside_installed": state["fireside_installed"],
                "bridges_installed": state["bridges_installed"],
                "connected_platforms": sorted(state["connected_platforms"]),
            }
            self._audit("computer_details", started, cmds, "ok", {"ready": host["ready"]})
            return res

        dl_now = host.get("download_mb") or 0
        if host.get("download_mb") is None:
            download_note = "I couldn't check which files this computer needs."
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
            "model": "Qwen3.5 2B",
            "memory": self._capacity(host.get("ram_available_gib"), host.get("ram_required_gib")),
            "storage": self._capacity(host.get("disk_free_gib"), host.get("disk_required_gib")),
            "summary": guidance(host),
            "download": download_note,
            "where_words_stay": PRIVACY_NOTE,
            "current_state": {
                "fireside_installed": state["fireside_installed"],
                "bridges_installed": state["bridges_installed"],
                "connected_platforms": sorted(state["connected_platforms"]),
            },
            "details_available": "Ask for technical details to see exact memory, storage, CPU, power, and folder numbers.",
            "next_step": "Ask permission before installing Fireside on this computer." if host["ready"]
                         else "Leave settings alone until the computer passes another check.",
        }
        self._audit("check_computer", started, cmds, "ok", {"ready": host["ready"], "download_mb": dl_now})
        return result

    @staticmethod
    def _capacity(free, needed):
        if free is None or needed is None:
            return "unknown"
        return "enough" if free >= needed else "not enough"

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
            for asset in (native_runtime(), MODEL):
                item = Path(seed_cache) / asset.name
                dest = cache_dir / item.name
                if not dest.exists() and verified(item, asset):
                    try:
                        os.link(item, dest)
                    except OSError:
                        shutil.copy2(item, dest)
        check = check_host(cache_dir)
        if not check["ready"]:
            raise RuntimeError(guidance(check))
        cp = self._run(self._fireside_cmd("runtime-start"), env=env, timeout=480, commands=cmds)
        if cp.returncode != 0:
            self._audit("install_fireside", started, cmds, "error", cp.stdout or cp.stderr)
            raise RuntimeError(cp.stdout.strip() or cp.stderr.strip() or "Could not start Fireside.")
        data = json.loads(cp.stdout)
        state = self._load_state()
        state["fireside_installed"] = True
        self._save_state(state)
        out = {
            "installed": True,
            "fireside_running": data.get("running", True),
            "model": data.get("model"),
            "check_reply": data.get("sample_check", "ok"),
            "where_files_stay": "Your local Fireside folder",
            "where_words_stay": PRIVACY_NOTE,
            "next_step": "Ask permission to install the agent bridges (deliberAIde, Pol.is, CONSUL Democracy, Decidim).",
        }
        self._audit("install_fireside", started, cmds, "ok", out)
        return out

    def install_bridges(self) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        venv = Path(self.cfg["bridges_venv"])
        marker = venv / ".fireside-installing"
        owner = str(self.manifest_path)
        if venv.exists():
            if self._load_state()["bridges_installed"]:
                return {"installed": True, "changed": False, "next_step": "Choose the sites to connect."}
            if not marker.is_file() or marker.read_text(encoding="utf-8") != owner:
                raise RuntimeError("The bridge folder is already in use. Leave it intact and check its contents.")
        else:
            venv.mkdir(parents=True)
            marker.write_text(owner, encoding="utf-8")
        cp_v = self._run(
            [self.cfg["bridges_python"], "-m", "venv", "--system-site-packages", str(venv)],
            timeout=120,
            commands=cmds,
        )
        if cp_v.returncode != 0:
            self._audit("install_bridges", started, cmds, "error", cp_v.stderr)
            raise RuntimeError("Could not create the isolated environment for the agent bridges.")
        scripts = venv / ("Scripts" if os.name == "nt" else "bin")
        pip_exe = str(scripts / ("pip.exe" if os.name == "nt" else "pip"))
        sources = self.cfg["bridge_sources"]
        cp_pip = self._run(
            [pip_exe, "install", "--no-index", "--disable-pip-version-check", "--no-deps", "--no-build-isolation", *sources],
            timeout=180,
            commands=cmds,
        )
        if cp_pip.returncode != 0:
            self._audit("install_bridges", started, cmds, "error", cp_pip.stderr)
            if "invalid command 'bdist_wheel'" in cp_pip.stderr:
                raise RuntimeError("One connector is missing its installable package. Supply a built wheel for offline installation.")
            raise RuntimeError("Agent bridge installation failed. The existing site settings are unchanged. Check the local installation log.")
        verified: list[str] = []
        for exe_name in ("deliberaide-cli", "polis", "consul", "decidim"):
            exe = str(scripts / (f"{exe_name}.exe" if os.name == "nt" else exe_name))
            chk = self._run([exe, "--help"], timeout=30, commands=cmds)
            if chk.returncode != 0:
                self._audit("install_bridges", started, cmds, "error", f"{exe_name} --help failed")
                raise RuntimeError(f"Installed agent bridge {exe_name} did not respond.")
            verified.append(exe_name)
        state = self._load_state()
        state["bridges_installed"] = True
        self._save_state(state)
        marker.unlink(missing_ok=True)
        out = {
            "installed": True,
            "agent_bridges_ready": verified,
            "what_they_do": {
                "deliberaide-cli": "reads group discussions, circle transcripts, and recommendation documents",
                "polis": "opens public votes, adds statements, moderates them, and reads back results",
                "consul": "publishes public proposals and checks site status",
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
            connected = _connected(state, norm)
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
                    "Decidim is not installed on this computer yet, so it is not connected here. "
                    "A bridge is available for it. "
                    "To connect a Decidim site, you need the site address and a sign-in token from the person who runs it "
                    "(plus the optional admin add-on if you want the assistant to create new processes). "
                    "To run Decidim's own writing helpers through Fireside, the site also needs a setting that points to your own computer."
                ),
            }
        else:
            res = {
                "platform": platform_name.strip(),
                "local_test_instance_available": False,
                "bridge_available": False,
                "connected_now": False,
                "honest_answer": (
                    f"There is no agent bridge installed for {platform_name.strip()} yet, and it is not connected here. "
                    "I can check whether the platform lets you choose where its AI runs. "
                    "For a new bridge we need a way to read or update the site with your permission. "
                    "If the vendor requires its own cloud for a feature, Fireside cannot run that feature locally."
                ),
            }
        self._audit("check_platform_support", started, cmds, "ok", {"platform": platform_name})
        return res

    def connect_platforms(self, platforms: list[str]) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if not state["fireside_installed"]:
            raise RuntimeError("Install Fireside first before connecting platforms.")
        if not state["bridges_installed"]:
            raise RuntimeError("Install the agent bridges first before connecting platforms.")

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

            elif name not in state["connected_platforms"]:
                raise RuntimeError("An existing installation needs review before connecting this site.")
            # Keep Undo available after a bridge or later platform fails.
            state["connected_platforms"][name] = {
                "label": pcfg["label"], "app_dir": str(app_dir), "settings_file": pcfg["settings_file"],
                "before_sha256": before_sha, "after_sha256": _sha256_file(settings_path),
                "connected_at": _now_iso(), "bridge_verified": False,
            }
            self._save_state(state)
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

            state["connected_platforms"][name]["bridge_verified"] = True
            self._save_state(state)
            results[name] = {
                "platform": pcfg["label"],
                "local_settings_updated": True,
                "native_site_ai_verified": False,
                "original_settings_backed_up": True,
                "bridge_verified": bridge_check,
                "local_url": pcfg.get("public_url") or pcfg["base_url"],
            }

        self._save_state(state)
        out = {
            "connected": results,
            "where_words_stay": PRIVACY_NOTE,
            "undo_available": "Every platform's original settings are backed up and can be restored with Undo.",
        }
        self._audit("connect_platforms", started, cmds, "ok", {"platforms": list(results)})
        return out

    def _unwrap_da(self, raw_stdout: str) -> Any:
        env = json.loads(raw_stdout)
        if isinstance(env, dict):
            if "response" in env and isinstance(env["response"], dict) and "body" in env["response"]:
                return env["response"]["body"]
            if "data" in env:
                return env["data"]
        return env

    def read_discussion(self) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if not _connected(state, "deliberaide"):
            raise RuntimeError("Connect deliberAIde first before reading the circles.")
        pcfg = self.cfg["platforms"]["deliberaide"]
        cli_env = self._cli_env()
        da_exe = self._bridge_exe("deliberaide-cli")
        web_base = pcfg["public_url"].rstrip("/")

        session_id = pcfg.get("session_id")
        if session_id:
            cp_list = self._run(
                [da_exe, "--profile", "local-demo", "--json", "discussions", "list-discussions",
                 "--session-id", session_id],
                env=cli_env, timeout=30, commands=cmds,
            )
            if cp_list.returncode != 0:
                raise RuntimeError("Could not list circles from deliberAIde.")
            list_raw = self._unwrap_da(cp_list.stdout)
            disc_items = list_raw.get("items", list_raw) if isinstance(list_raw, dict) else list_raw
            if not isinstance(disc_items, list) or not disc_items:
                raise RuntimeError("No circles found in the local deliberAIde session.")

            def _sort_key(d: dict[str, Any]) -> tuple[int, str]:
                s = d.get("settings") or {}
                return (int(s.get("circle_index", 999)), str(d.get("title") or ""))

            disc_items = sorted(disc_items, key=_sort_key)

            circles_out: list[dict[str, Any]] = []
            all_languages: list[str] = []
            question = ""
            addressed_to = ""
            short_topic = ""
            is_technical_test = False
            total_statements = 0

            for c_idx, disc_stub in enumerate(disc_items, start=1):
                did = str(disc_stub["id"])
                settings_blob = disc_stub.get("settings")
                disc = disc_stub
                if not isinstance(settings_blob, dict) or "segments_meta" not in settings_blob:
                    cp_d = self._run(
                        [da_exe, "--profile", "local-demo", "--json", "discussions", "get-discussion",
                         "--discussion-id", did],
                        env=cli_env, timeout=30, commands=cmds,
                    )
                    if cp_d.returncode == 0:
                        disc = self._unwrap_da(cp_d.stdout)
                        settings_blob = disc.get("settings") or {}
                    else:
                        settings_blob = settings_blob or {}

                question = question or str(settings_blob.get("question") or "")
                addressed_to = addressed_to or str(settings_blob.get("addressed_to") or "")
                short_topic = short_topic or str(settings_blob.get("short_topic") or "")
                if settings_blob.get("is_technical_test"):
                    is_technical_test = True

                cp_segs = self._run(
                    [da_exe, "--profile", "local-demo", "--json", "segments", "list-segments",
                     "--discussion-id", did, "--final-only", "true", "--limit", "100"],
                    env=cli_env, timeout=30, commands=cmds,
                )
                if cp_segs.returncode != 0:
                    raise RuntimeError(f"Could not read statements for circle '{disc.get('title', did)}'.")
                segs_raw = self._unwrap_da(cp_segs.stdout)
                seg_items = segs_raw.get("items", segs_raw) if isinstance(segs_raw, dict) else segs_raw
                seg_meta_map = settings_blob.get("segments_meta") or {}

                disc_url = f"{web_base}/studio/discuss/{did}"
                circle_langs: list[str] = []
                stmts_out: list[dict[str, Any]] = []
                for item in seg_items:
                    idx = int(item.get("citation_index") or item.get("segment_index") or 1)
                    meta = seg_meta_map.get(str(idx)) or {}
                    lang = str(meta.get("language") or item.get("detected_language") or "en")
                    if lang not in circle_langs:
                        circle_langs.append(lang)
                    if lang not in all_languages:
                        all_languages.append(lang)
                    row: dict[str, Any] = {
                        "citation": meta.get("citation") or item.get("speaker_id") or f"C{c_idx}-S{idx}",
                        "language": lang,
                        "original_text": item.get("text_anonymized") or item.get("text") or "",
                        "support_or_dissent": meta.get("support_or_dissent") or "",
                        "page_reference": meta.get("page_reference") or "",
                        "source_url": meta.get("source_url") or settings_blob.get("source_url") or "",
                        "local_segment_url": f"{disc_url}#segment-{item['id']}" if item.get("id") else disc_url,
                    }
                    en_trans = (item.get("text_anonymized_translated") or "").strip()
                    if en_trans and en_trans != row["original_text"]:
                        row["english_working_translation"] = en_trans
                    stmts_out.append(row)
                    total_statements += 1

                circles_out.append(
                    {
                        "circle_index": c_idx,
                        "process": settings_blob.get("process") or disc.get("title") or f"Circle {c_idx}",
                        "languages": circle_langs,
                        "discussion_url": disc_url,
                        "source_url": settings_blob.get("source_url") or "",
                        "statements": stmts_out,
                    }
                )

            state["active_material"] = {
                "question": question,
                "short_topic": short_topic,
                "addressed_to": addressed_to,
                "is_technical_test": is_technical_test,
                "circles_count": len(circles_out),
                "total_statements": total_statements,
                "languages": all_languages,
                "sources": [
                    {key: st.get(key, "") for key in ("citation", "source_url", "local_segment_url", "language", "support_or_dissent")}
                    for circle in circles_out for st in circle["statements"]
                ],
            }
            self._save_state(state)

            out = {
                "platform": "deliberAIde (local test instance)",
                "question": question,
                "addressed_to": addressed_to,
                "is_technical_test": is_technical_test,
                "circles_count": len(circles_out),
                "total_statements": total_statements,
                "languages": all_languages,
                "circles": circles_out,
                "instruction": (
                    "Read all circles' statements in their original languages. Bring together agreements, "
                    "differences, conditions, and minority views across all circles, keeping every statement "
                    "linked to its source URL, local deliberAIde link, and original language. Never invent "
                    "statements, alter their meaning, or lose a minority view. Draft 5 to 6 clear, neutral "
                    "Pol.is voting statements covering both shared red lines/agreements and minority views, "
                    "and ask the organiser for permission before opening the vote."
                ),
            }
            self._audit("read_discussion", started, cmds, "ok", {"circles": len(circles_out), "segments": total_statements})
            return out

        # Single-discussion fallback path
        cp_disc = self._run(
            [da_exe, "--profile", "local-demo", "--json", "discussions", "get-discussion",
             "--discussion-id", pcfg["discussion_id"]],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_disc.returncode != 0:
            raise RuntimeError("Could not read discussion from deliberAIde.")
        disc = self._unwrap_da(cp_disc.stdout)

        cp_art = self._run(
            [da_exe, "--profile", "local-demo", "--json", "artifacts", "get-artifact",
             "--artifact-id", pcfg["artifact_id"]],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_art.returncode != 0:
            raise RuntimeError("Could not read recommendation document from deliberAIde.")
        art = self._unwrap_da(cp_art.stdout)

        cp_segs = self._run(
            [da_exe, "--profile", "local-demo", "--json", "artifacts", "list-artifact-discussion-segments",
             "--artifact-id", pcfg["artifact_id"], "--final-only", "true"],
            env=cli_env, timeout=30, commands=cmds,
        )
        if cp_segs.returncode != 0:
            raise RuntimeError("Could not read transcript segments from deliberAIde.")
        segs_raw = self._unwrap_da(cp_segs.stdout)
        items = segs_raw.get("items", segs_raw) if isinstance(segs_raw, dict) else segs_raw

        disc_url = f"{web_base}/studio/discuss/{pcfg['discussion_id']}"
        segments = []
        for item in items:
            idx = item.get("citation_index") or item.get("segment_index")
            segments.append(
                {
                    "citation": f"S{idx}",
                    "speaker": item.get("speaker_id") or "Participant",
                    "language": item.get("detected_language") or "en",
                    "text": item.get("text_anonymized") or item.get("text") or "",
                    "source_url": f"{disc_url}#segment-{item['id']}" if item.get("id") else disc_url,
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
        if not _connected(state, "polis"):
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
        participant_url = (pcfg.get("participation_url") or "").rstrip("/")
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
            "participant_url": f"{participant_url}/{cid}" if participant_url else None,
            "next_step": "Open the participant page on this laptop. The separate results page only shows counts.",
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
        if not re.fullmatch(r"[a-zA-Z0-9]{1,32}", cid) or cid != vote_meta.get("conversation_id"):
            raise RuntimeError("Choose the local conversation opened for this discussion.")
        if not _connected(state, "polis"):
            raise RuntimeError("Connect Pol.is first.")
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
        if not votes_csv.is_file() or not comments_csv.is_file():
            raise RuntimeError("The export is incomplete. Check the vote again before drawing conclusions.")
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
        mat = state.get("active_material") or {}
        addressed = mat.get("addressed_to") or ""
        if not results or {r["statement"] for r in results} != set(vote_meta["statements"]):
            raise RuntimeError("The statements changed. Review them before preparing a proposal.")
        simulated = bool(self.cfg.get("simulated_responses"))
        out = {
            "conversation_id": cid,
            "vote_url": vote_url,
            "total_voters": len(voters),
            "statement_results": results,
            "responses_are_simulated": simulated,
            "published_sources": mat.get("sources", []),
            "addressed_to": addressed,
            "question": mat.get("question") or "",
            "instruction": (
                ("All local responses are simulated. Label them as a test and keep them separate from the published findings. "
                 if simulated else "") +
                "Report the exact vote tallies without changing any number. Draft the public CONSUL Democracy "
                "proposal addressed to the named institution, including reasons, conditions, minority views, "
                "vote numbers, original languages and published sources, plus clickable links back to each "
                "deliberAIde segment and to the Pol.is vote URL. Ask the organiser for permission before publishing."
            ),
        }
        self._audit("read_vote_results", started, cmds, "ok", {"cid": cid, "voters": len(voters), "rows": len(results)})
        return out

    def publish_proposal(self, title: str, summary: str, body: str) -> dict[str, Any]:
        started = time.monotonic()
        cmds: list[dict[str, Any]] = []
        state = self._load_state()
        if not _connected(state, "consul"):
            raise RuntimeError("Connect CONSUL Democracy first before publishing a proposal.")
        clean_title = title.strip()[:80]
        clean_summary = summary.strip()[:200]
        clean_body = body.strip()
        vote_url = (state.get("vote") or {}).get("vote_url")
        material = state.get("active_material") or {}
        sources = material.get("sources", [])
        hrefs = {html.unescape(url) for url in re.findall(r'<a href="([^"]+)">', _markdown_to_html(clean_body))}
        required = {vote_url}
        for source in sources:
            required.update((source["source_url"], source["local_segment_url"].split("#")[0]))
        linked = hrefs | {url.split("#segment-")[0] for url in hrefs}
        if not vote_url or not required.issubset(linked) or (material.get("circles_count") and not sources):
            raise RuntimeError(
                "Please link back to this Pol.is vote, each discussion and each original report before publishing."
            )
        if self.cfg.get("simulated_responses") and not re.search(r"\bsimulated\b", clean_body, re.I):
            raise RuntimeError("The proposal must identify these responses as simulated.")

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
            raise RuntimeError("Could not publish proposal to CONSUL Democracy: " + (cp.stderr.strip() or cp.stdout.strip())[:250])

        created = json.loads(cp.stdout)
        rec = created.get("data", created)
        if isinstance(rec, dict) and "record" in rec:
            rec = rec["record"]
        pid = rec.get("id")
        prop_url = f"{pcfg['public_url'].rstrip('/')}/proposals/{pid}"
        state["published_proposal"] = {
            "id": pid,
            "title": clean_title,
            "summary": clean_summary,
            "body": clean_body,
            "url": prop_url,
            "published_at": _now_iso(),
        }
        self._save_state(state)
        out = {
            "published": True,
            "proposal_id": pid,
            "title": clean_title,
            "proposal_url": prop_url,
            "links_verified": False,
            "next_step": "Open the CONSUL Democracy proposal link to review it, or ask to undo the setup when finished.",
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
            del state["connected_platforms"][name]
            self._save_state(state)

        cp_stop = self._run(self._fireside_cmd("runtime-stop"), env=fs_env, timeout=60, commands=cmds)
        cp_stat = self._run(self._fireside_cmd("runtime-status"), env=fs_env, timeout=30, commands=cmds)
        rt_running = True
        if cp_stat.returncode == 0:
            rt_running = bool(json.loads(cp_stat.stdout).get("running", False))

        if cp_stop.returncode or rt_running:
            raise RuntimeError("The site settings have been restored. I could not verify that Fireside stopped.")

        # Only remove the known disposable homes in this rehearsal folder.
        profiles_removed = True
        for key, home_dir in self.cfg["cli_homes"].items():
            p = Path(home_dir)
            if p.exists():
                site = key.removesuffix("_CLI_HOME").lower()
                expected = self.manifest_path.parent / "cli-homes" / site
                if site not in {"deliberaide", "polis", "consul", "decidim"} or p.resolve() != expected or p != expected:
                    profiles_removed = False
                    continue
                shutil.rmtree(p)

        state["connected_platforms"] = {}
        state["fireside_installed"] = False
        self._save_state(state)
        out = {
            "undone": True,
            "fireside_stopped": (cp_stop.returncode == 0 and not rt_running),
            "platforms_restored": restored,
            "all_settings_match_original": bool(restored) and all(v["restored_byte_for_byte"] for v in restored.values()),
            "temporary_bridge_profiles_removed": profiles_removed,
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
                        "description": "Install and start Fireside on this computer so the group runs it itself. Ask the organiser for permission before calling.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Install Fireside", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "install_bridges",
                        "description": "Install the prepared agent bridges on this computer when requested. The assistant shows a confirmation before running.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Install agent bridges", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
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
                        "description": "Back up original settings and connect named local platforms (consul, polis, deliberaide) to Fireside and their agent bridges. Ask for permission first.",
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
                        "description": "Read all circles' statements in their original languages and source links from the local deliberAIde test instance. Read-only.",
                        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        "annotations": {"title": "Read circles from deliberAIde", "readOnlyHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "open_vote",
                        "description": "Open a new public vote on the local Pol.is test instance with statements from the circles. Ask the organiser for permission before calling.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "topic": {"type": "string", "description": "Short title for the vote."},
                                "description": {"type": "string", "description": "Short plain explanation of the vote with a link to the source circles."},
                                "statements": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Clear voting statements (each under 140 characters if possible, neutral and grounded in what participants actually said).",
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
                        "description": "Publish the shared result addressed to a named institution—with reasons, conditions, minority views, exact vote tallies, and source links—to the local CONSUL Democracy test site. Ask the organiser for permission before calling.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string", "description": "Proposal title (under 80 characters)."},
                                "summary": {"type": "string", "description": "One-sentence summary (under 200 characters)."},
                                "body": {"type": "string", "description": "Full text addressed to the named institution, with reasons, conditions, minority views, exact vote tallies, original languages, and clickable links back to the deliberAIde segments, published sources, and Pol.is vote."},
                            },
                            "required": ["title", "summary", "body"],
                            "additionalProperties": False,
                        },
                        "annotations": {"title": "Publish proposal to CONSUL Democracy", "readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "undo_setup",
                        "description": "Restore every connected platform's original settings byte-for-byte, stop Fireside, and verify the original files are back. Ask for permission first.",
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
        except (json.JSONDecodeError, UnicodeDecodeError):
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
    # Read JSON as UTF-8 bytes even when Windows pipes default to the system code page.
    serve(OrganiserHub(args.manifest), sys.stdin.buffer, sys.stdout)

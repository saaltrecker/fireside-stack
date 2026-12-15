"""Inspect only the selected app. Return capabilities, never configuration values."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from .connectors import PROFILES
from .runtime import MODEL, SetupError, native_runtime, verified

COMPOSE = ("compose.yaml", "compose.yml", "docker-compose.yml", "docker-compose.yaml")
# Only configure a protocol when the app actually declares its endpoint and credential.
FIELDS = {
    "openai": ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"),
    "anthropic": ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"),
    "ollama": ("OLLAMA_HOST", "OLLAMA_API_KEY", "OLLAMA_MODEL"),
}
ENV_LINE = re.compile(r"^[ \t]*(?:export[ \t]+)?([A-Za-z_][A-Za-z_0-9]*)[ \t]*=(.*)$")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(root, rel):
    path = root / rel
    if path.is_symlink() or path.resolve() != path or not path.is_file() or path.stat().st_size > 1_000_000:
        raise SetupError("Use a regular local configuration file in the selected app.")
    data = path.read_bytes()
    if b"\x00" in data:
        raise SetupError("Unsupported configuration format.")
    try:
        data.decode("utf-8")
    except UnicodeError as exc:
        raise SetupError("This configuration needs a UTF-8 adapter.") from exc
    return data


def keys_from_env(data):
    keys = set()
    for line in data.decode().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = ENV_LINE.fullmatch(line)
        if not match or match[1] in keys:
            raise SetupError("Complex or duplicate settings need a review. No changes made.")
        value = match[2].strip()
        if value.startswith(("'", '"', chr(96))) and (len(value) < 2 or not value.endswith(value[0])):
            raise SetupError("Multiline settings need a review. No changes made.")
        keys.add(match[1])
    return keys


def compatible(keys):
    matches = [p for p, fields in FIELDS.items() if set(fields[:2]).issubset(keys)]
    if any(FIELDS[p][2] not in keys for p in matches):
        raise SetupError("This app selects its model elsewhere. Check which local model names it accepts first.")
    return matches


def compose_targets(raw, consul, polis):
    try:
        spec = yaml.safe_load(raw)
        services = spec["services"]
        candidates = []
        for name, service in services.items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
                raise ValueError
            env = service.get("environment") or {}
            keys = {k.split("=", 1)[0] for k in env}
            if consul and name in ("app", "worker", "sidekiq"):
                profiles = ["consul"]
            elif polis and name == "delphi" and "OLLAMA_HOST" in keys:
                profiles = ["polis"]
            else:
                profiles = compatible(keys)
            for profile in profiles:
                if service.get("network_mode") or (service.get("networks") and not isinstance(service["networks"], list)):
                    raise SetupError("The app has custom networking. Check its private network before connecting.")
                candidates.append((profile, name, keys))
        return candidates
    except (yaml.YAMLError, ValueError, AttributeError, KeyError, TypeError, RecursionError) as exc:
        raise SetupError("Could not identify services in this deployment.") from exc


@dataclass
class Plan:
    root: Path
    profile: str
    file: str
    before: bytes
    keys: set
    compose: str = ""
    services: tuple = ()
    deployment: bytes = b""

    @property
    def fingerprint(self):
        parts = [str(self.root), self.profile, self.file, digest(self.before), self.compose,
                 digest(self.deployment), self.services, MODEL.sha]
        return digest(json.dumps(parts).encode())[:24]

    def public(self, cache=None):
        note = (" Check a public proposal in both languages before using translations with residents."
                if self.profile == "consul" else "")
        if self.compose:
            return dict(action="prepare_private_deployment", application=self.root.name,
                        interface=PROFILES[self.profile].name, services=self.services,
                        summary="This site runs on a server. Check that computer before changing the site." + note,
                        approval=self.fingerprint)
        package = native_runtime()
        missing = [asset for asset in (package, MODEL)
                   if cache is None or not verified(cache / asset.name, asset)]
        from .preflight import check_host
        host = check_host(cache, verified_missing_bytes=sum(a.size for a in missing)) if cache is not None else None
        approval = digest(json.dumps([self.fingerprint, package.sha,
                                     [asset.sha for asset in missing]]).encode())[:24]
        return dict(action="connect_local_app", application=self.root.name,
                    interface=PROFILES[self.profile].name, runtime=package.name,
                    download_mb=(sum(asset.size for asset in missing) + 999999) // 1000000,
                    computer=host,
                    summary="Fireside will save your current settings and connect the app to AI on this computer." + note,
                    approval=approval)

    def changes(self, base, key):
        p = PROFILES[self.profile]
        if self.profile == "consul":
            return {"FIRESIDE_KEY": key}
        if self.profile == "polis":
            return dict(OLLAMA_HOST=base, OLLAMA_MODEL=p.model, OLLAMA_API_KEY=key, LLM_PROVIDER="ollama")
        url, token, model = FIELDS[self.profile]
        changes = {url: p.endpoint(base), token: key}
        if model in self.keys:
            changes[model] = p.model
        return changes

    def replacement(self, base, key):
        text = self.before.decode()
        nl = "\r\n" if "\r\n" in text else "\n"
        lines = text.splitlines(keepends=True)
        if self.profile == "consul":
            start = next(i for i, line in enumerate(lines) if line.strip() == "llm: &llm")
            stop = next((i for i in range(start+1, len(lines)) if re.match(r"^\S", lines[i])), len(lines))
            if any(re.match(r"^\s+openai_api_(base|key)\s*:", line) for line in lines[start+1:stop]):
                raise SetupError("This instance already has OpenAI settings. Review the existing provider first.")
            secret = '<%= ENV.fetch("FIRESIDE_KEY").to_json %>' if self.compose else json.dumps(key)
            lines.insert(start + 1, f'  openai_api_base: "{base}/v1"{nl}  openai_api_key: {secret}{nl}')
        else:
            changes = self.changes(base, key)
            for i, line in enumerate(lines):
                match = ENV_LINE.fullmatch(line.rstrip("\r\n"))
                if match and match[1] in changes:
                    lines[i] = f"{match[1]}={changes[match[1]]}" + line[len(line.rstrip("\r\n")):]
        return "".join(lines).encode()


def inspect_app(directory):
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise SetupError("I need access to the computer or server running this app.")
    consul = (root / "app/lib/llm/config.rb").is_file() and (root / "config/llm_prompts.yml").is_file()
    polis = (root / "delphi/umap_narrative/topic_naming.py").is_file()
    compose = [name for name in COMPOSE if (root / name).is_file()]
    if len(compose) > 1 or any(root.glob("*compose.override.y*ml")):
        raise SetupError("Multiple deployment files found. Confirm the active installation before connecting.")
    if compose:
        raw = read(root, compose[0])
        candidates = compose_targets(raw, consul, polis)
        if len(candidates) != 1 and not (candidates and all(p == "consul" for p, _, _ in candidates)):
            raise SetupError("No single AI integration found. Inspect the active app’s supported provider settings.")
        profile, _, keys = candidates[0]
        plan = Plan(root, profile, "", b"", keys, compose[0], tuple(c[1] for c in candidates), raw)
        if profile != "consul":
            return plan
    elif consul:
        plan = Plan(root, "consul", "", b"", set())
    elif (root / ".env").is_file():
        raw = read(root, ".env")
        keys = keys_from_env(raw)
        candidates = compatible(keys)
        if len(candidates) == 1:
            return Plan(root, candidates[0], ".env", raw, keys)
        raise SetupError("No single AI provider is identifiable. Check which connection the app actually uses.")
    else:
        raise SetupError("No active settings found here. Locate the installed app or ask for access to its host.")
    plan.file = "config/secrets.yml"
    if not (root / plan.file).is_file():
        raise SetupError("This looks like a source checkout. I need access to the installed application.")
    plan.before = read(root, plan.file)
    if len(re.findall(rb"(?m)^llm: &llm\r?$", plan.before)) != 1:
        raise SetupError("This version uses different AI settings. No changes made.")
    plan.replacement("http://fireside:8100", "test")
    return plan


def ensure_private(root, name):
    if any((parent / ".git").exists() for parent in (root, *root.parents)):
        # Keep new keys out of history. Never capture config values in command output.
        check = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--", name],
                               capture_output=True, timeout=10)
        if check.returncode:
            raise SetupError("The settings file is tracked or could enter version control. Use private app settings.")


def private_mode(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or (
            hasattr(os, "geteuid") and info.st_uid != os.geteuid()):
        raise SetupError("The selected file is shared or belongs to a different account.")
    mode = stat.S_IMODE(info.st_mode)
    if os.name != "nt" and mode & 0o077:
        raise SetupError("The app settings are accessible to other accounts. Protect the file first.")
    return mode


def atomic(path, content, expected=None):
    """Refuse concurrent edits, symlinks and changes to another user's file."""
    mode = private_mode(path) if expected is not None else 0o600
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(content)
        tmp.chmod(mode)
        if expected is not None and (path.is_symlink() or path.read_bytes() != expected):
            raise SetupError("The app changed during setup. Inspect it again before continuing.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

"""Export application code and fixed operator instructions, never local runtime state."""
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

from .connectors import PROFILES
from .runtime import MODEL
from .plan import digest

SERVER = "http://fireside:8100"
KEY_NAMES = {"consul": "FIRESIDE_KEY", "polis": "OLLAMA_API_KEY", "openai": "OPENAI_API_KEY",
             "anthropic": "ANTHROPIC_API_KEY", "ollama": "OLLAMA_API_KEY"}


def guide(platform):
    profile = PROFILES[platform]
    var = KEY_NAMES[platform]
    service = {"consul": "app", "polis": "delphi"}.get(platform, "your-app")
    return f"""Fireside   /   {profile.name}   /   Private Docker trial

1. On the application server

Extract this bundle to an empty directory outside your web root. Review the
files. Run python3 install.py on a Linux host with Python 3.10+ and Docker
Compose v2. Use a host with no existing fireside project or fireside_clients
network. First run needs network access for the public Qwen3.5 2B test
model, images and Python packages. The installer checks the model SHA-256,
generates a private key on this server and tests a real model response.
Treat this as a staging trial. Pin and review image and package versions
before deployment. The small model can give incorrect translations.

2. Give the app private access

The installer leaves your current application unchanged. In its Compose
configuration, add the external network below and attach ONLY the server
and workers that need it. Keep their existing networks. This example assumes
the service was using the default network. Adjust the service name and path.
Keep runtime/ private. The client.env file sets {var}.
Ensure the app uses that variable and remove any conflicting value in its
environment section. Never reuse a cloud key or send this key to a cloud URL.

services:
  {service}:
    networks: [default, fireside_clients]
    env_file: [/absolute/path/to/fireside/runtime/client.env]
networks:
  fireside_clients:
    external: true

3. Configure the platform

{profile.snippet(SERVER)}

{profile.steps}

Base URL   {profile.endpoint(SERVER)}
Model      {profile.model} (an alias for the local model)
Credential {var} from runtime/client.env

Recreate affected containers after environment or network changes. Test with
invented text. Check the reply in the platform and verify the corresponding
successful call with docker compose exec fireside tail /tmp/fireside/calls.jsonl
from this directory. The gateway check alone cannot verify the platform.
For CONSUL, keep external photo suggestions disabled. The gateway adapts
the default 2.6.1 translation prompt for German, English and Spanish by
sending the latest field separately with a translation instruction.
For Delphi, use the
Ollama Python client with bearer support, not unauthenticated setup scripts.

4. Undo

Restore your platform settings and networks and recreate its containers.
Run docker compose down in this folder. The model and keys remain in runtime/.
Gateway logs live in the container's temporary filesystem. No host port is
published. The model network is separate from the application network.
"""


def export_bundle(platform, destination, *, plan=None):
    root = Path(__file__).resolve().parents[1]
    server = root / "setup_app/server"
    config = {**asdict(MODEL), "client_var": KEY_NAMES[platform]}
    if plan:
        # Generate the app change from known fields, without embedding its existing settings.
        config.update(compose=plan.compose, services=plan.services, source_sha=digest(plan.deployment),
                      values=plan.changes(SERVER, "REPLACE_WITH_LOCAL_KEY"),
                      consul=platform == "consul", settings_sha=digest(plan.before))
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as z:
        automatic = ("Assistant setup on the application host\n\n"
                     "After reviewing the files run python3 install.py in this directory. Once ready,\n"
                     "run python3 connect.py APP_DIRECTORY to validate the running services.\n"
                     "With permission to recreate the affected containers, repeat with --apply.\n"
                     "Keep this directory private. Reuse the generated runtime/connection.yaml as\n"
                     "the last Compose file in future deployments. To revert run the same command\n"
                     "with --undo. Complete the app-side feature check described below.\n\n"
                     "Manual reference\n\n") if plan else ""
        z.writestr("CONNECT.txt", automatic + guide(platform))
        z.writestr("connection.json", json.dumps(config, indent=2))
        z.writestr(".dockerignore", "*\n!requirements.txt\n!gateway/\n!gateway/**/*.py\n")
        z.writestr(".gitignore", "runtime/\n")
        compose = (server / "compose.yaml").read_text(encoding="utf-8")
        if platform == "consul":
            compose = compose.replace("FS_CHAT_ENGINE: upstream", 'FS_CHAT_ENGINE: upstream\n      FS_CONSUL_TRANSLATION: "true"')
        z.writestr("compose.yaml", compose)
        for name in ("Dockerfile", "install.py"):
            z.write(server / name, name)
        if plan:
            z.write(server / "connect.py", "connect.py")
        z.write(root / "requirements.txt", "requirements.txt")
        for path in sorted((root / "gateway").rglob("*.py")):
            z.write(path, path.relative_to(root))

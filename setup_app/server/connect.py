"""Connect an already-running Compose deployment using a private override."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, help_text):
    if not condition:
        raise SystemExit(help_text)


def write_private(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def overlay(config, services, key):
    updates = {}
    for name in config["services"]:
        service = services[name]
        networks = list(service.get("networks") or ["default"])
        require(not service.get("network_mode") and "fireside_clients" not in networks,
                "Review this service's custom network configuration.")
        env = dict(config["values"])
        env[config["client_var"]] = key
        updates[name] = {"networks": [*networks, "fireside_clients"], "environment": env}
    return {"services": updates, "networks": {"fireside_clients": {"external": True}}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--apply", action="store_true")
    actions.add_argument("--undo", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.app.resolve()
    here = Path(__file__).resolve().parent
    runtime = here / "runtime"
    config = json.loads((here / "connection.json").read_text())
    source = root / config["compose"]
    require(source.resolve().parent == root and sha(source.read_bytes()) == config["source_sha"],
            "The application changed. Inspect it again before connecting.")
    require(not any(root.glob("*compose.override.y*ml")) and not os.getenv("COMPOSE_FILE"),
            "Review the existing deployment overrides before connecting.")
    base = ["docker", "compose", "-f", str(source)]
    extra = runtime / "connection.yaml"
    attached = [*base, "-f", str(extra)]
    names = config["services"]
    settings = root / "config/secrets.yml"
    original = runtime / "original.yml"
    applied = runtime / "applied.json"

    def run(command):
        result = subprocess.run(command, cwd=root, capture_output=True, timeout=180)
        require(result.returncode == 0, "Compose operation failed. Review the running app and private recovery files.")
        return result.stdout

    restart = ["up", "-d", "--no-deps", "--no-build", "--pull", "never", *names]
    if args.undo:
        require(applied.is_file(), "No managed change to undo.")
        if config["consul"]:
            saved = original.read_bytes()
            require(sha(saved) == config["settings_sha"] and
                    sha(settings.read_bytes()) in (config["settings_sha"], json.loads(applied.read_text())["after"]),
                    "Settings changed. Restore the backup manually after reviewing the edits.")
            write_private(settings, saved)
        run(base + restart)
        for file in (extra, original, applied):
            file.unlink(missing_ok=True)
        print("Restored the original service configuration. The private gateway can now be stopped.")
        return

    require(not applied.exists() and not extra.exists(), "A connection has already been prepared here.")
    active = run(base + ["ps", "--status", "running", "--services"]).decode().splitlines()
    require(set(names).issubset(active), "The selected services are not running on this host.")
    spec = json.loads(run(base + ["config", "--format", "json"]))
    require("fireside_clients" not in spec.get("networks", {}), "The private network name is already in use.")
    key = (runtime / "client.env").read_text().strip().split("=", 1)[1]
    require(len(key) == 43, "Check the generated gateway key.")
    change = overlay(config, spec["services"], key)
    if config["consul"]:
        require(settings.resolve() == settings and settings.is_file() and settings.stat().st_uid == os.geteuid()
                and settings.stat().st_nlink == 1 and settings.stat().st_mode & 0o077 == 0,
                "Review ownership and permissions on the application settings.")
        before = settings.read_bytes()
        require(sha(before) == config["settings_sha"], "The app's AI settings have changed.")
        nl = b"\r\n" if b"\r\n" in before else b"\n"
        marker = b"llm: &llm" + nl
        require(before.count(marker) == 1, "The AI configuration format is different.")
        after = before.replace(marker, marker + b'  openai_api_base: "http://fireside:8100/v1"' + nl
                               + b'  openai_api_key: <%= ENV.fetch("FIRESIDE_KEY").to_json %>' + nl)
    print("Selected services:", ", ".join(names))
    if not args.apply:
        print("Ready for review. Applying this change recreates only the selected services.")
        return

    # Only the private server directory contains the generated credential.
    write_private(extra, json.dumps(change).encode())
    try:
        final = json.loads(run(attached + ["config", "--format", "json"]))
        for name in names:
            svc = final["services"][name]
            require("fireside_clients" in svc["networks"] and
                    all(svc["environment"].get(k) == v for k, v in change["services"][name]["environment"].items()),
                    "The effective deployment differs from the intended change.")
    except BaseException:
        extra.unlink(missing_ok=True)
        raise
    if config["consul"]:
        write_private(original, before)
    write_private(applied, json.dumps({"after": sha(after) if config["consul"] else None}).encode())
    if config["consul"]:
        write_private(settings, after)
    run(attached + restart)
    print("Services updated. Use a fictional example in the app to verify its AI feature.")


if __name__ == "__main__":
    main()

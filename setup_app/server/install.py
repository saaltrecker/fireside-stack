"""Run from a generated Fireside bundle on a Linux host with Docker Compose v2."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
from urllib.request import urlopen


def fetch_model(folder, config):
    target = folder / "starter.gguf"
    digest = hashlib.sha256()
    if not target.is_file():
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
            path = Path(temp.name)
        try:
            with urlopen(config["url"], timeout=60) as response, path.open("wb") as file:
                if not response.url.startswith("https://"):
                    raise ValueError("Expected HTTPS")
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    if file.tell() + len(block) > config["size"]:
                        raise ValueError("Unexpected model size")
                    file.write(block)
                    digest.update(block)
            if digest.hexdigest() != config["sha"]:
                raise ValueError("Model verification failed")
            path.chmod(0o644)  # Public model weights, parent directory is owner-only.
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
    else:
        with target.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != config["sha"]:
            raise ValueError("Unexpected model file. Check runtime/starter.gguf.")


def key_files(folder, client_var):
    gateway = folder / "gateway.env"
    if not gateway.exists():
        with gateway.open("x") as f:
            f.write("FS_API_KEY=" + secrets.token_urlsafe(32) + "\n")
    key = gateway.read_text().strip().removeprefix("FS_API_KEY=")
    if len(key) != 43 or not all(c.isascii() and (c.isalnum() or c in "_-") for c in key):
        raise ValueError("Check the existing gateway key.")
    client = folder / "client.env"
    content = client_var + "=" + key + "\n"
    if client.exists() and client.read_text() != content:
        raise ValueError("Check the existing client.env before changing connectors.")
    client.write_text(content)
    for file in (gateway, client):
        file.chmod(0o600)


PROBE = """
import json, os, urllib.request
req = urllib.request.Request('http://127.0.0.1:8100/v1/chat/completions',
    data=json.dumps(dict(model='fireside-local', messages=[dict(role='user', content='Reply with one word: park or bus. Which has wheels?')],
                         max_tokens=24, temperature=0, stream=False)).encode(),
    headers={'Authorization': 'Bearer ' + os.environ['FS_API_KEY'], 'Content-Type': 'application/json'})
with urllib.request.urlopen(req,timeout=60) as result:
    if json.load(result)['choices'][0]['message']['content'].strip().casefold().rstrip('.!') != 'bus':
        raise ValueError('Incorrect answer to the transport question')
"""


def main():
    os.chdir(Path(__file__).resolve().parent)
    os.umask(0o077)
    config = json.loads(Path("connection.json").read_text())
    folder = Path("runtime")
    folder.mkdir(exist_ok=True, mode=0o700)
    folder.chmod(0o700)
    compose = ["docker", "compose", "-f", "compose.yaml"]
    subprocess.run([*compose, "version"], check=True)
    key_files(folder, config["client_var"])
    subprocess.run([*compose, "config", "--quiet"], check=True)
    print(f"Checking the starter model. The first run downloads about {(config['size'] + 999999) // 1000000} MB.", flush=True)
    fetch_model(folder, config)
    subprocess.run([*compose, "up", "-d", "--build"], check=True)
    print("Waiting for a real response from the private gateway…", flush=True)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        reply = subprocess.run([*compose, "exec", "-T", "fireside", "python", "-c", PROBE],
                               capture_output=True)
        if reply.returncode == 0:
            print("Gateway answered. Follow CONNECT.txt to connect the application.")
            return
        time.sleep(3)
    raise SystemExit("No model reply yet. Check docker compose ps and logs. Existing services were left running.")


if __name__ == "__main__":
    main()

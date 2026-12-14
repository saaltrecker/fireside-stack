"""Exercise Fireside through a fictional app in an isolated runner home."""
from __future__ import annotations

import argparse
import shutil
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


OLD_KEY = "fictional-old-key"
PROPOSALS = (
    ("Add a Saturday bus route to connect the market with the train station.", "Transport"),
    ("Protect affordable rental apartments and build new flats for families.", "Housing"),
    ("Plant 12 new shade trees beside the playground in the public garden.", "Parks"),
    ("Extend the cycle path and add protected bike lanes along Main Street.", "Transport"),
    ("Turn the vacant office into apartments for low-income households.", "Housing"),
    ("Improve accessibility of walking trails in our municipal park.", "Parks"),
)
ORIGINAL = (
    b"# Fictional town proposal app\r\n"
    b"OPENAI_BASE_URL=https://example.invalid/v1\r\n"
    b"OPENAI_API_KEY=fictional-old-key\r\n"
    b"OPENAI_MODEL=old-model\r\n"
    b"APP_LABEL=Willow Park\r\n"
)


class SmokeFailure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise SmokeFailure(message)


def pass_step(message):
    print(message, flush=True)


def private_home(root):
    home = root / "home"
    local = home / "AppData" / "Local"
    roaming = home / "AppData" / "Roaming"
    temp = root / "tmp"
    for path in (local, roaming, temp):
        path.mkdir(mode=0o700, parents=True)
    inherited = {"PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC",
                 "NUMBER_OF_PROCESSORS", "RUNNER_TRACKING_ID"}
    env = {key: value for key, value in os.environ.items() if key.upper() in inherited}
    env.update(HOME=str(home), USERPROFILE=str(home), LOCALAPPDATA=str(local),
               APPDATA=str(roaming), TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp),
               PYTHONDONTWRITEBYTECODE="1")
    if os.name == "nt":
        return env, local / "Fireside"
    if sys.platform == "darwin":
        return env, home / "Library" / "Application Support" / "Fireside"
    return env, home / ".local" / "share" / "fireside"


def invoke(launcher, app, env, action, *options, expected=0, timeout=30):
    settings = app / ".env"

    def app_key():
        return next((line.partition("=")[2].strip() for line in settings.read_text(
            encoding="utf-8").splitlines() if line.startswith("OPENAI_API_KEY=")), "")

    previous_key = app_key()
    try:
        result = subprocess.run(
            [*launcher, action, str(app), *options], env=env, cwd=app.parent,
            capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        raise SmokeFailure(f"{action} timed out") from None
    require("Failed to extract" not in result.stderr, f"{action}: desktop executable could not unpack")
    require(result.returncode == expected, f"{action} returned exit {result.returncode}")
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        raise SmokeFailure(f"{action} did not return JSON") from None
    require(isinstance(payload, dict), f"{action} did not return a JSON object")
    disallowed = {OLD_KEY, previous_key, app_key()} - {""}
    require(all(key not in result.stdout and key not in result.stderr for key in disallowed),
            f"{action} exposed a credential")
    return payload


def verify_plan(call, app, state, expected_runtime):
    require(call("status").get("installed") is False, "Fixture is already connected")
    plan = call("plan")
    require(plan.get("action") == "connect_local_app", "Plan did not identify a local app")
    require(plan.get("interface") == "OpenAI-compatible app", "Plan did not identify the provider")
    require(plan.get("runtime") == expected_runtime, "Plan selected the wrong native runtime")
    approval = plan.get("approval")
    require(isinstance(approval, str) and approval, "Plan did not return an approval value")
    settings = app / ".env"
    require(settings.read_bytes() == ORIGINAL and not state.exists(), "Plan changed local state")
    # Change private settings after planning. The old approval must fail before downloads.
    edited = ORIGINAL + b"SETTING_CHANGED=1\r\n"
    settings.write_bytes(edited)
    refused = call("install", "--approve", approval, expected=1)
    require("current plan" in refused.get("error", ""), "Installer accepted a stale plan")
    require(settings.read_bytes() == edited and not (state / "models").exists(),
            "Rejected installation changed settings or acquired a model")
    settings.write_bytes(ORIGINAL)
    fresh = call("plan")
    require(fresh.get("approval") == approval, "Plan changed after restoring original settings")
    pass_step("Found the fictional app's AI settings and checked that a changed plan needs a fresh review.")
    return approval


def read_connection(settings):
    content = settings.read_bytes()
    require(b"# Fictional town proposal app\r\n" in content
            and content.endswith(b"APP_LABEL=Willow Park\r\n"),
            "Install changed unrelated settings")
    values = dict(line.split("=", 1) for line in content.decode().splitlines() if "=" in line)
    endpoint = re.fullmatch(r"http://127\.0\.0\.1:(\d{1,5})/v1", values.get("OPENAI_BASE_URL", ""))
    require(endpoint and 1 <= int(endpoint[1]) <= 65535, "App URL must be a loopback gateway")
    key, model = values.get("OPENAI_API_KEY", ""), values.get("OPENAI_MODEL", "")
    require(len(key) == 43 and key != OLD_KEY, "The app did not receive a new gateway key")
    require(model == "fireside-local", "The app did not receive the local model")
    return int(endpoint[1]), key, model


def chat(port, key, model, proposal=None):
    prompt = (
        "A fictional town proposes planting three shade trees in Willow Park. "
        "Which department should review it, parks or transit? Answer with one word."
    )
    if proposal is not None:
        prompt = (
            "Choose exactly one topic for the fictional town proposal: "
            "Transport, Housing, or Parks. Reply with the topic name only. "
            "Proposal: " + proposal
        )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "max_tokens": 24 if proposal is not None else 40,
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        with connection.getresponse() as response:
            return response.status, json.loads(response.read()) if response.status == 200 else {}
    finally:
        connection.close()


def verify_reply(connection, proposal=None, expected=None):
    code, response = chat(*connection, proposal=proposal)
    require(code == 200, f"The fictional app's AI request returned HTTP {code}")
    try:
        text = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise SmokeFailure("The gateway did not return an OpenAI chat reply") from None
    if expected is not None:
        require(isinstance(text, str) and text.strip() == expected,
                f"The fictional app needed the exact topic {expected}")
    else:
        require(isinstance(text, str) and text.strip().casefold().rstrip(".!") in {"park", "parks"},
                "The local model did not route the fictional proposal to parks")


def verify_status(call, *, ready, observed):
    status = call("status")
    require(status.get("gateway_ready") is ready, "Unexpected gateway readiness")
    require(status.get("client_call_observed") is observed, "Unexpected app-call observation")
    require(status.get("configuration_unchanged") is True, "App settings changed unexpectedly")


def wait_closed(port):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        with socket.socket() as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return
        time.sleep(0.2)
    raise SmokeFailure("Gateway did not close its loopback port")


def restart(call, app, connection):
    require(call("stop").get("stopped") is True, "Stop failed")
    wait_closed(connection[0])
    verify_status(call, ready=False, observed=True)
    call("start", timeout=240)
    require(read_connection(app / ".env") == connection, "Start changed the app's connection")
    verify_status(call, ready=True, observed=False)
    verify_reply(connection)
    verify_reply(connection, *PROPOSALS[0])
    verify_status(call, ready=True, observed=True)
    pass_step("Stopped and restarted the local service, then checked another reply through the same app settings.")


def verify_live(call, app, approval):
    settings = app / ".env"
    try:
        call("install", "--approve", approval, timeout=900)
        connection = read_connection(settings)
        port, _, model = connection
        verify_status(call, ready=True, observed=False)
        for bad_key in (None, OLD_KEY):
            rejected, _ = chat(port, bad_key, model)
            require(rejected == 401, "The gateway accepted a missing or old credential")
        verify_status(call, ready=True, observed=False)
        verify_reply(connection)
        for proposal, expected in PROPOSALS:
            verify_reply(connection, proposal, expected)
        verify_status(call, ready=True, observed=True)
        pass_step("Rejected invalid access and verified all six proposal topics and the parks reply.")
        restart(call, app, connection)
        require(call("undo").get("restored") is True, "Undo did not report restoration")
        require(settings.read_bytes() == ORIGINAL, "Undo did not restore the original settings bytes")
        wait_closed(port)
        require(call("status").get("installed") is False, "Undo left the app registered")
    except Exception:
        try:
            call("undo")
        except Exception:
            print("Cleanup could not verify restoration in the disposable home.", file=sys.stderr)
        raise
    pass_step("Undid the connection, confirmed the service stopped and restored the original settings byte for byte.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    launcher = parser.add_mutually_exclusive_group(required=True)
    launcher.add_argument("--executable", type=Path, help="Built desktop executable for a real smoke test")
    launcher.add_argument("--source", type=Path, help="Source launcher for a download-free plan check")
    parser.add_argument("--expect-runtime", required=True, help="Native runtime filename expected in the plan")
    parser.add_argument("--cache", type=Path, help="Reuse a previously downloaded runtime and model. Both still require pinned checksums.")
    args = parser.parse_args()
    command = ([str(args.executable.resolve(strict=True))] if args.executable else
               [sys.executable, "-B", str(args.source.resolve(strict=True))])
    with tempfile.TemporaryDirectory(prefix="fireside-smoke-") as directory:
        root = Path(directory).resolve()
        env, state = private_home(root)
        app = root / "Willow Park"
        app.mkdir(mode=0o700)
        settings = app / ".env"
        settings.touch(mode=0o600)
        settings.write_bytes(ORIGINAL)

        def call(action, *options, **kwargs):
            return invoke(command, app, env, action, *options, **kwargs)

        approval = verify_plan(call, app, state, args.expect_runtime)
        if args.executable:
            if args.cache:
                (state / "models").mkdir(parents=True, exist_ok=True)
                for name in (args.expect_runtime, "Qwen3.5-2B-Q4_K_M.gguf"):
                    require(Path(name).name == name, "Use only asset filenames")
                    shutil.copyfile(args.cache / name, state / "models" / name)
                cached = call("plan")
                require(cached.get("download_mb") == 0, "Installer did not recognize the verified cache")
                require(cached["approval"] != approval, "Approval ignored a change in required downloads")
                approval = cached["approval"]
            verify_live(call, app, approval)


if __name__ == "__main__":
    try:
        main()
    except SmokeFailure as exc:
        sys.exit(f"Desktop smoke failed: {exc}")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        # Avoid dumping paths, settings, HTTP messages or locally generated keys.
        sys.exit(f"Desktop smoke failed: {type(exc).__name__}")

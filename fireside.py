"""Assistant entry point. All public commands print one credential-free JSON object."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

import httpx
import psutil

from setup_app.bundle import export_bundle
from setup_app.connectors import PROFILES, check
from setup_app.plan import SetupError, atomic, digest, ensure_private, inspect_app, private_mode, read
from setup_app.runtime import MODEL, Session, headers, installed_model


def home():
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"]) / "Fireside"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Fireside"
    return Path.home() / ".local/share/fireside"


def working(root):
    return home() / "apps" / digest(os.fsencode(os.path.normcase(str(root))))[:20]


def save(path, data):
    atomic(path, json.dumps(data).encode())


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def running(record):
    try:
        proc = psutil.Process(record["pid"])
        return (abs(proc.create_time() - record["created"]) < 0.1
                and proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE)
    except (psutil.Error, KeyError):
        return False


@contextlib.contextmanager
def locked(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    file = folder / "operation.lock"
    with file.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SetupError("Another setup is running for this app.") from exc
        yield


def serve(root, profile, nonce, port, asset):
    """Owned background worker. It never writes application configuration."""
    folder = working(root)
    job = folder / (nonce + ".json")
    stop = folder / (nonce + ".stop")
    session = Session(folder, cache=home() / "models", asset=asset)
    shared = active_runtime(asset)
    try:
        # Installation downloads happen before spawning. No network fallback on restart.
        session.start(port=port, consul_translation=profile == "consul" and asset == MODEL, backend=shared)
        check(session, PROFILES[profile])
        save(job, dict(pid=os.getpid(), created=psutil.Process().create_time(), base=session.base,
                       nonce=nonce, profile=profile, model_sha=asset.sha, shared_backend=bool(shared),
                       offset=(folder / "data/calls.jsonl").stat().st_size))
        while not stop.exists() and session.thread.is_alive() and (shared is not None or session.process.poll() is None):
            time.sleep(0.35)
    except Exception:
        save(job, {"error": "Fireside couldn't start on this computer."})
        return 1
    finally:
        session.close()
        stop.unlink(missing_ok=True)
    return 0


def runtime_dir():
    return home() / "runtime"


def active_runtime(asset=MODEL):
    folder = runtime_dir()
    record_path = folder / "runtime.json"
    key_path = folder / "runtime.key"
    if not record_path.is_file() or not key_path.is_file():
        return None
    try:
        record = load(record_path)
        if not running(record) or record.get("model_sha") != asset.sha:
            return None
        key = key_path.read_text(encoding="ascii").strip()
        with httpx.Client(timeout=3, trust_env=False, headers=headers(key)) as c:
            if not c.get(record["base"] + "/models").is_success:
                return None
        return (record["base"], key, record.get("model") or "fireside-local")
    except (OSError, ValueError, KeyError, httpx.HTTPError):
        return None


def serve_runtime(nonce, asset):
    """Shared local model process so multiple apps on one computer share one model in RAM."""
    folder = runtime_dir()
    job = folder / (nonce + ".json")
    stop = folder / (nonce + ".stop")
    session = Session(folder, cache=home() / "models", asset=asset)
    try:
        session.starter(allow_download=False)
        atomic(folder / "runtime.key", session.backend_key.encode("ascii"))
        save(job, dict(pid=os.getpid(), created=psutil.Process().create_time(),
                       base=session.backend, model=session.model, nonce=nonce, model_sha=asset.sha))
        while not stop.exists() and session.process is not None and session.process.poll() is None:
            time.sleep(0.35)
    except Exception:
        save(job, {"error": "Fireside couldn't start the local model on this computer."})
        return 1
    finally:
        session.close()
        stop.unlink(missing_ok=True)
    return 0


def start_shared_runtime(*, allow_download=True, asset=MODEL):
    from setup_app.runtime import acquire, native_runtime
    import threading
    folder = runtime_dir()
    with locked(folder):
        existing = active_runtime(asset)
        if existing:
            rec = load(folder / "runtime.json")
            return dict(running=True, started_now=False, model=asset.name,
                        model_dir=str(home() / "models"), pid=rec["pid"])
        cache = home() / "models"
        cache.mkdir(mode=0o700, exist_ok=True, parents=True)
        for package in (native_runtime(), asset):
            acquire(cache, package, allow_download, lambda _: None, threading.Event())
        nonce = secrets.token_hex(16)
        args = [sys.executable]
        if not getattr(sys, "frozen", False):
            args.append(str(Path(__file__).resolve()))
        args.extend(["_runtime_serve", str(folder), "--nonce", nonce, "--model-sha", asset.sha])
        env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1", PYTHONDONTWRITEBYTECODE="1")
        opts = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        proc = subprocess.Popen(args, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **opts)
        job = folder / (nonce + ".json")
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and proc.poll() is None:
            if job.exists():
                result = load(job)
                if result.get("error"):
                    raise SetupError(result["error"])
                save(folder / "runtime.json", result)
                job.unlink(missing_ok=True)
                key = (folder / "runtime.key").read_text(encoding="ascii").strip()
                with httpx.Client(base_url=result["base"], trust_env=False, headers=headers(key), timeout=90) as c:
                    resp = c.post("/chat/completions", json={
                        "model": result["model"],
                        "messages": [{"role": "user", "content": "Reply with one word: park or bus. Which has wheels?"}],
                        "max_tokens": 16, "temperature": 0, "stream": False,
                    }).raise_for_status().json()
                    reply = resp["choices"][0]["message"]["content"].strip()
                return dict(running=True, started_now=True, model=asset.name,
                            model_dir=str(cache), sample_check=reply, pid=result["pid"])
            time.sleep(0.25)
        (folder / (nonce + ".stop")).touch()
        raise SetupError("Could not start Fireside's local model. Check available memory.")


def stop_shared_runtime():
    folder = runtime_dir()
    if not folder.exists():
        return {"stopped": True, "was_running": False}
    with locked(folder):
        record_path = folder / "runtime.json"
        was_running = False
        if record_path.is_file():
            record = load(record_path)
            was_running = running(record)
            stop_worker(folder, record)
            record_path.unlink(missing_ok=True)
        (folder / "runtime.key").unlink(missing_ok=True)
        return {"stopped": True, "was_running": was_running}


def spawn(root, profile, port=0, *, allow_download=False, asset=MODEL):
    from setup_app.runtime import acquire, native_runtime
    import threading
    folder = working(root)
    cache = home() / "models"
    cache.mkdir(mode=0o700, exist_ok=True, parents=True)
    for package in (native_runtime(), asset):
        acquire(cache, package, allow_download and port == 0, lambda _: None, threading.Event())
    nonce = secrets.token_hex(16)
    args = [sys.executable]
    if not getattr(sys, "frozen", False):
        args.append(str(Path(__file__).resolve()))
    args.extend(["_serve", str(root), "--profile", profile, "--nonce", nonce, "--port", str(port)])
    args.extend(["--model-sha", asset.sha])
    env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1", PYTHONDONTWRITEBYTECODE="1")
    opts = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen(args, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **opts)
    job = folder / (nonce + ".json")
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline and proc.poll() is None:
        if job.exists():
            result = load(job)
            if result.get("error"):
                raise SetupError(result["error"])
            return result
        time.sleep(0.25)
    (folder / (nonce + ".stop")).touch()
    raise SetupError("Could not start Fireside. Check available memory and whether the local port is free.")


def stop_worker(folder, record):
    if running(record):
        (folder / (record["nonce"] + ".stop")).touch()
        end = time.monotonic() + 12
        while running(record) and time.monotonic() < end:
            time.sleep(0.2)
        if running(record):
            raise SetupError("Stop requested. Check status and retry before changing the configuration.")


def state(root, folder, receipt):
    live, observed = False, False
    if running(receipt):
        key = (folder / "gateway.key").read_text(encoding="ascii")
        try:
            with httpx.Client(timeout=4, trust_env=False, headers=headers(key)) as c:
                result = c.get(receipt["base"] + "/status").raise_for_status().json()
                live = result["jobs"]["chat"]["available"] is True
        except (httpx.HTTPError, KeyError, ValueError):
            pass
    with (folder / "data/calls.jsonl").open("rb") as f:
        f.seek(receipt["offset"])
        for line in f:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if (entry.get("job") in {"chat", "responses", "anthropic_messages", "ollama"}
                    and "models" not in entry.get("sizes", {})
                    and entry.get("outcome") == "ok" and entry.get("status_code") == 200):
                observed = True
                break
    return dict(gateway_ready=live, client_call_observed=observed,
                configuration_unchanged=digest(read(root, receipt["file"])) == receipt["after"],
                next_step="Confirm the result in the app." if observed else
                "Reopen the site and try the feature with public information.")


def apply_local(plan, folder, *, allow_download=False):
    ensure_private(plan.root, plan.file)
    private_mode(plan.root / plan.file)
    current = spawn(plan.root, plan.profile, allow_download=allow_download)
    try:
        key = (folder / "gateway.key").read_text(encoding="ascii")
        replacement = plan.replacement(current["base"], key)
        current.update(file=plan.file, after=digest(replacement), before=digest(plan.before))
        # Persist a recovery record before touching the app. No credential appears in stdout.
        atomic(folder / "original", plan.before)
        save(folder / "receipt.json", current)
        atomic(plan.root / plan.file, replacement, plan.before)
    except BaseException:
        stop_worker(folder, current)
        raise
    return state(plan.root, folder, current)


def restore(root, folder, receipt):
    target = receipt["file"]
    now = read(root, target)
    before = (folder / "original").read_bytes()
    if digest(before) != receipt["before"] or digest(now) not in (receipt["before"], receipt["after"]):
        raise SetupError("The settings changed since installation. I kept the backup and left your edits intact.")
    if now != before:
        atomic(root / target, before, now)
    stop_worker(folder, receipt)
    for name in ("receipt.json", "original", "gateway.key", receipt["nonce"] + ".json"):
        (folder / name).unlink(missing_ok=True)
    return {"restored": True, "next_step": "Reload the app to use its previous settings."}


def command(args):
    if args.action == "_runtime_serve":
        if not args.nonce or len(args.nonce) != 32 or not all(c in "0123456789abcdef" for c in args.nonce):
            raise SetupError("Invalid launch.")
        return serve_runtime(args.nonce, installed_model({"model_sha": args.model_sha}))
    if args.action == "runtime-start":
        return start_shared_runtime(allow_download=True)
    if args.action == "runtime-stop":
        return stop_shared_runtime()
    if args.action == "runtime-status":
        rt = active_runtime()
        return {"running": rt is not None, "model": MODEL.name if rt else None}
    root = Path(args.application).expanduser().resolve()
    folder = working(root)
    receipt = folder / "receipt.json"
    if args.action == "_serve":
        if not args.nonce or not args.profile or len(args.nonce) != 32 or not all(c in "0123456789abcdef" for c in args.nonce):
            raise SetupError("Invalid launch.")
        return serve(root, args.profile, args.nonce, args.port, installed_model({"model_sha": args.model_sha}))
    if args.action in ("status", "plan"):
        if receipt.exists():
            return state(root, folder, load(receipt))
        if args.action == "status":
            return {"installed": False}
        return inspect_app(root).public(home() / "models")
    if home().resolve().is_relative_to(root):
        raise SetupError("Select the specific application directory, not the entire user account.")
    with locked(folder):
        if receipt.exists():
            record = load(receipt)
            if args.action == "undo":
                return restore(root, folder, record)
            if args.action == "stop":
                stop_worker(folder, record)
                return {"stopped": True, "settings_preserved": True}
            if args.action == "start" and not running(record):
                if digest(read(root, record["file"])) != record["after"]:
                    raise SetupError("Settings changed. Review them before restarting.")
                key_path = folder / "gateway.key"
                key = key_path.read_bytes() if key_path.is_file() else b""
                if not re.fullmatch(rb"[A-Za-z0-9_-]{43}", key) or key not in read(root, record["file"]):
                    raise SetupError("The original key is missing or changed. Restore it or undo the connection.")
                new = spawn(root, record["profile"], int(record["base"].rsplit(":", 1)[1]),
                            asset=installed_model(record))
                old_job = folder / (record["nonce"] + ".json")
                record.update(new)
                try:
                    save(receipt, record)
                except BaseException:
                    stop_worker(folder, new)
                    raise
                old_job.unlink(missing_ok=True)
            return state(root, folder, record)
        if args.action != "install":
            raise SetupError("No desktop installation found for this app.")
        plan = inspect_app(root)
        changes = plan.public(home() / "models")
        if args.approve != changes["approval"]:
            raise SetupError("Review the current plan before installing. The app may have changed.")
        if plan.compose:
            bundle = folder / "fireside-server.zip"
            export_bundle(plan.profile, bundle, plan=plan)
            return dict(prepared=str(bundle), app_changed=False, next_step="Run the reviewed bundle on the app host.")
        computer = changes.get("computer")
        if computer is not None and not computer["ready"]:
            if active_runtime() is None or psutil.virtual_memory().available < 1_500_000_000:
                raise SetupError(" ".join(computer["issues"]))
        return apply_local(plan, folder, allow_download=changes["download_mb"] > 0)


def main():
    if os.name != "nt":
        os.umask(0o077)
    if len(sys.argv) == 1:
        if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            print("No graphical session. Use Fireside plan APP_DIRECTORY for assistant-led setup.")
            return 2
        try:
            from setup_app.desktop import show
        except ImportError:
            print("This Python lacks Tk. Use the desktop build or run Fireside plan APP_DIRECTORY.")
            return 2
        show(command)
        return 0
    parser = argparse.ArgumentParser(description="Manage local AI for a selected application.")
    parser.add_argument("action", choices=[
        "plan", "install", "status", "start", "stop", "undo", "_serve",
        "runtime-start", "runtime-stop", "runtime-status", "_runtime_serve",
    ])
    parser.add_argument("application", nargs="?", default=".")
    parser.add_argument("--approve")
    parser.add_argument("--profile", choices=list(PROFILES), help=argparse.SUPPRESS)
    parser.add_argument("--nonce", help=argparse.SUPPRESS)
    parser.add_argument("--model-sha", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        result = command(args)
        if isinstance(result, int):
            return result
        print(json.dumps(result))
        return 0
    except Exception as exc:
        error = str(exc) if isinstance(exc, SetupError) else "Setup could not complete. Check local access and available storage."
        print(json.dumps({"error": error, "category": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Verified local starter runtime and owned, loopback-only gateway lifecycle."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import httpx
import psutil
import uvicorn

from gateway.app import create_app
from gateway.config import Settings

HOST = "127.0.0.1"
ALIASES = {k: "*" for k in ("fireside-local", "gpt-4o-mini", "gpt-4o", "llama3.1:8b", "llama3", "claude-sonnet-4-5")}


@dataclass(frozen=True)
class Asset:
    url: str
    size: int
    sha: str

    @property
    def name(self):
        return self.url.rsplit("/", 1)[1]


LEGACY_MODEL = Asset(
    "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf",
    639446688, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031")
MODEL = Asset(
    "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf",
    1280835840, "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223")
RUNTIME = {
    12: Asset("https://github.com/ggml-org/llama.cpp/releases/download/b12858/llama-b12858-bin-win-cpu-arm64.zip",
              13445359, "74d570544ccc3c5320a82ed47ad4aae34473913d30e1d9be7e4bdeb0dfcba1f2"),
    9: Asset("https://github.com/ggml-org/llama.cpp/releases/download/b12858/llama-b12858-bin-win-cpu-x64.zip",
             25421298, "6be1a0b1e55219299935126468fe50f5b9b74656bbb940492627574dc1c77f31"),
}
UNIX = {
    ("Darwin", "arm64"): ("macos-arm64", 16968191, "dcbce69c616b9638b6bd0b2eb256567cce633d926497f96a790d6505e515f99c"),
    ("Darwin", "x86_64"): ("macos-x64", 12700231, "06adcb26fd8addd4de9f1e107019edd00b1f75c3801a0ed4fc5418e1aa81e88e"),
    ("Linux", "aarch64"): ("ubuntu-arm64", 19138650, "634b54622a0e30adea1e1b602b8fadb5ef68f77b1a6e29c0d50f4f9db6d55e5c"),
    ("Linux", "x86_64"): ("ubuntu-x64", 23598475, "ad3157ecc1cc5be078d3b3928b425bd57dfea1b180e5788cc11bf3571aa9ece6"),
}


class SetupError(Exception):
    """Only operator-safe messages should be shown in the setup UI."""


def installed_model(receipt):
    # Preview installations predating model pinning always used the first starter.
    sha = receipt.get("model_sha", LEGACY_MODEL.sha)
    for asset in (MODEL, LEGACY_MODEL):
        if asset.sha == sha:
            return asset
    raise SetupError("This connection requires a different Fireside version. Its settings are unchanged.")


def native_runtime():
    if os.name == "nt":
        machine, native = ctypes.c_ushort(), ctypes.c_ushort()
        if ctypes.windll.kernel32.IsWow64Process2(
                ctypes.c_void_p(-1), ctypes.byref(machine), ctypes.byref(native)):
            if native.value == 0xAA64:
                return RUNTIME[12]
            if native.value == 0x8664:
                return RUNTIME[9]
    system, arch = platform.system(), platform.machine().lower()
    if system == "Darwin" and arch == "x86_64":
        # Python itself may be translated by Rosetta on Apple Silicon.
        try:
            if subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.optional.arm64"],
                                       stderr=subprocess.DEVNULL, timeout=3).strip() == b"1":
                arch = "arm64"
        except (OSError, subprocess.SubprocessError):
            pass
    if system == "Linux" and arch == "arm64":
        arch = "aarch64"
    spec = UNIX.get((system, arch))
    if spec:
        target, size, digest = spec
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/b12858/llama-b12858-bin-{target}.tar.gz"
        return Asset(url, size, digest)
    raise SetupError("No verified starter runtime is available for this computer.")


def unpack(package, work):
    if package.suffix == ".zip":
        with zipfile.ZipFile(package) as z:
            for entry in z.infolist():
                name = Path(entry.filename).name
                if name == "llama-server.exe" or name.lower().endswith(".dll"):
                    with z.open(entry) as src, (work / name).open("xb") as dest:
                        shutil.copyfileobj(src, dest)
        return work / "llama-server.exe"
    # Flatten the verified archive. Only local library names can be link targets.
    links = {}
    with tarfile.open(package, "r:gz") as archive:
        for entry in archive:
            name = Path(entry.name).name
            if name != "llama-server" and not re.fullmatch(r"lib[\w.+-]+\.(?:dylib|so(?:\.\d+)*)", name):
                continue
            if entry.isfile():
                with archive.extractfile(entry) as src, (work / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
                (work / name).chmod(0o700)
            elif entry.issym() or entry.islnk():
                links[name] = Path(entry.linkname).name
    for name, target in links.items():
        if target.startswith("lib") and "/" not in target:
            (work / name).symlink_to(target)
    return work / "llama-server"


def verified(path, asset):
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == asset.sha


def acquire(folder, asset, allow_download, report, cancel):
    path = folder / asset.name
    report("Checking " + asset.name)
    if verified(path, asset):
        return path
    if not allow_download:
        raise SetupError("The starter is missing or damaged. Choose Download to install it.")
    if shutil.disk_usage(folder).free < asset.size + 200_000_000:
        raise SetupError("Free at least 2 GB of disk space and try again.")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
    try:
        try:
            with urlopen(asset.url, timeout=30) as response, tmp.open("wb") as f:
                if not response.url.startswith("https://"):
                    raise SetupError("Download needs a secure connection.")
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    if cancel.is_set():
                        raise SetupError("Download cancelled.")
                    if f.tell() + len(chunk) > asset.size:
                        raise SetupError("Unexpected download size. Nothing was installed.")
                    f.write(chunk)
                    report(f"Downloading {asset.name}   {100 * f.tell() // asset.size}%")
        except OSError as exc:
            raise SetupError("Download failed. Check access to GitHub and Hugging Face, then retry.") from exc
        if not verified(tmp, asset):
            raise SetupError("Checksum mismatch. The download was discarded.")
        tmp.replace(path)
        return path
    finally:
        tmp.unlink(missing_ok=True)


def headers(key):
    return {"Authorization": "Bearer " + key} if key else {}


def discover():
    # The operator explicitly asks to check these three local model ports.
    models = []
    with httpx.Client(trust_env=False, timeout=1) as client:
        for port in (1234, 11434, 8080):
            try:
                reply = client.get(f"http://{HOST}:{port}/v1/models").raise_for_status().json()
                for row in reply["data"][:30]:
                    name = row["id"]
                    if (isinstance(name, str) and name.isascii() and name.isprintable()
                            and 0 < len(name) <= 128 and "embed" not in name.lower()
                            and "cloud" not in name.lower()):
                        models.append((port, name))
            except (httpx.HTTPError, TypeError, KeyError, ValueError):
                continue
    return models


def bind(port):
    sock = socket.socket()
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif port:
            # Reuse a recently closed listener while still refusing another active Fireside.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, port))
        return sock
    except OSError as exc:
        sock.close()
        raise SetupError(f"Local port {port} is busy. Close the other instance and try again.") from exc


class Session:
    def __init__(self, folder, report=lambda message: None, *, cache=None, asset=None):
        self.asset = asset or MODEL
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.cache = Path(cache) if cache else self.folder
        self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.report = report
        self.cancel = threading.Event()
        self.process = self.thread = self.server = self.work = self.socket = None
        self.key = self.base = self.backend_key = self.backend = self.model = ""

    def wait(self, ready, running):
        end = time.monotonic() + 120
        while not self.cancel.is_set() and time.monotonic() < end:
            if not running():
                raise SetupError("The service stopped. Check memory and try again.")
            try:
                if ready():
                    return
            except httpx.HTTPError:
                pass
            self.cancel.wait(0.25)
        raise SetupError("The service did not start. Check available memory and the local model.")

    def starter(self, allow_download=False):
        if self.process is not None and self.process.poll() is None:
            return
        if psutil.virtual_memory().available < self.asset.size + 1024**3:
            raise SetupError("Free about 2.5 GB of memory before starting the model.")
        package = acquire(self.cache, native_runtime(), allow_download, self.report, self.cancel)
        model = acquire(self.cache, self.asset, allow_download, self.report, self.cancel)
        self.report("Starting the local model…")
        self.work = tempfile.TemporaryDirectory(dir=self.folder)
        work = Path(self.work.name)
        executable = unpack(package, work)
        self.backend_key = secrets.token_urlsafe(32)
        auth = work / "runtime.key"
        auth.write_text(self.backend_key + "\n", encoding="ascii")
        with bind(0) as sock:
            port = sock.getsockname()[1]
        self.model, self.backend = "fireside-local", f"http://{HOST}:{port}/v1"
        # Avoid inheriting platform secrets or llama.cpp configuration from the shell.
        env = {k: v for k, v in os.environ.items() if k.upper() in
               {"SYSTEMROOT", "WINDIR", "TMP", "TEMP", "NUMBER_OF_PROCESSORS", "USERPROFILE", "LOCALAPPDATA"}}
        if os.name != "nt":
            env.update(LD_LIBRARY_PATH=str(work), DYLD_LIBRARY_PATH=str(work), HOME=str(work))
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
        self.process = subprocess.Popen(
            [str(executable), "--model", str(model), "--host", HOST, "--port", str(port),
             "--api-key-file", str(auth), "--alias", self.model, "--ctx-size", "4096", "--parallel", "1",
             "--no-repack", "--batch-size", "128", "--ubatch-size", "128",
             "--threads", "2", "--threads-batch", "2", "--no-webui", "--no-mmproj", "--no-agent",
             "--reasoning", "off", "--log-disable", "--offline"],
            cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=flags)
        with httpx.Client(trust_env=False, timeout=2, headers=headers(self.backend_key)) as client:
            self.wait(lambda: client.get(self.backend + "/models").is_success,
                      lambda: self.process.poll() is None)
        auth.unlink(missing_ok=True)

    def start(self, selected=None, port=8100, allow_download=False, *, consul_translation=False, backend=None):
        self.socket = bind(port)
        self.base = f"http://{HOST}:{self.socket.getsockname()[1]}"
        if backend:
            backend_url, backend_key, model_name = backend
            if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{2,5}/v1", str(backend_url)):
                raise SetupError("Shared local model must listen on this computer only.")
            self.backend, self.backend_key, self.model = backend_url, backend_key, model_name
        elif selected:
            model_port, self.model = selected
            if model_port not in (1234, 11434, 8080):
                raise SetupError("Choose a model discovered on this computer.")
            self.backend, self.backend_key = f"http://{HOST}:{model_port}/v1", ""
        else:
            self.starter(allow_download)
        self.report("Checking the local service and model…")
        keyfile = self.folder / "gateway.key"
        if not keyfile.exists():
            with keyfile.open("x", encoding="ascii") as f:
                f.write(secrets.token_urlsafe(32))
        self.key = keyfile.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", self.key):
            raise SetupError("Invalid local gateway key. Restore or remove gateway.key and restart.")
        cfg = Settings(chat_engine="upstream", llm_base=self.backend, llm_model=self.model,
                       consul_translation=consul_translation,
                       llm_model_aliases=ALIASES, api_key=self.key, llm_api_key=self.backend_key,
                       data_dir=str(self.folder / "data"), log_path=str(self.folder / "data/calls.jsonl"),
                       warmup_timeout_s=90)
        self.server = uvicorn.Server(uvicorn.Config(
            create_app(settings=cfg), host=HOST, port=port, log_config=None, log_level="warning",
            access_log=False, proxy_headers=False, loop="asyncio", http="h11", ws="websockets",
            lifespan="on", timeout_graceful_shutdown=4))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True)
        self.thread.start()
        self.wait(lambda: self.server.started, self.thread.is_alive)
        with httpx.Client(trust_env=False, headers=headers(self.key), timeout=5) as client:
            self.wait(lambda: client.get(self.base + "/status").raise_for_status().json()["jobs"]["chat"]["available"],
                      self.thread.is_alive)

    def close(self):
        self.cancel.set()
        if self.server:
            self.server.should_exit = True
        if self.thread:
            self.thread.join(timeout=6)
        if self.socket:
            self.socket.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        if self.work:
            self.work.cleanup()

"""Offline checks for platform selection, permission failures and restart boundaries."""
import io
import os
import tarfile
from types import SimpleNamespace

import pytest

import fireside
from setup_app import runtime
from setup_app.plan import SetupError, digest, inspect_app


@pytest.mark.parametrize("system,arch,apple_silicon,expected", [
    ("Darwin", "arm64", False, "macos-arm64"),
    ("Darwin", "x86_64", True, "macos-arm64"),
    ("Darwin", "x86_64", False, "macos-x64"),
    ("Linux", "arm64", False, "ubuntu-arm64"),
    ("Linux", "aarch64", False, "ubuntu-arm64"),
    ("Linux", "x86_64", False, "ubuntu-x64"),
    ("Linux", "i686", False, None),
])
def test_unix_runtime(monkeypatch, system, arch, apple_silicon, expected):
    monkeypatch.setattr(runtime, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(runtime.platform, "system", lambda: system)
    monkeypatch.setattr(runtime.platform, "machine", lambda: arch)
    monkeypatch.setattr(runtime.subprocess, "check_output",
                        lambda *a, **k: b"1\n" if apple_silicon else b"0\n")
    if not expected:
        with pytest.raises(SetupError, match="No verified"):
            runtime.native_runtime()
    else:
        asset = runtime.native_runtime()
        assert asset.name == f"llama-b12858-bin-{expected}.tar.gz"
        assert len(asset.sha) == 64 and asset.size > 0


@pytest.mark.parametrize("arch,target", [(0xAA64, "arm64"), (0x8664, "x64")])
def test_windows_native_arch_over_interpreter(monkeypatch, arch, target):
    def detected(handle, process_machine, native):
        native._obj.value = arch
        return 1
    monkeypatch.setattr(runtime, "os", SimpleNamespace(name="nt"))
    fake = SimpleNamespace(kernel32=SimpleNamespace(IsWow64Process2=detected))
    monkeypatch.setattr(runtime.ctypes, "windll", fake, raising=False)
    assert runtime.native_runtime().name.endswith(f"-win-cpu-{target}.zip")


@pytest.mark.skipif(os.name == "nt", reason="Unix shared libraries use symlinks")
def test_flatten_unix_libraries_and_keep_links_local(tmp_path):
    package = tmp_path / "model.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in ("bin/llama-server", "bin/libmodel.so.1.0", "other/extra-file"):
            info = tarfile.TarInfo(name)
            info.size = 3
            archive.addfile(info, io.BytesIO(b"abc"))
        for name, target in (("libmodel.so", "../bin/libmodel.so.1.0"), ("libother.so", "/etc/passwd")):
            info = tarfile.TarInfo("bin/" + name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            archive.addfile(info)
    work = tmp_path / "work"
    work.mkdir()
    exe = runtime.unpack(package, work)
    assert exe.read_bytes() == b"abc" and exe.stat().st_mode & 0o777 == 0o700
    assert (work / "libmodel.so").resolve() == work / "libmodel.so.1.0"
    assert not (work / "libother.so").is_symlink()
    assert not (work / "extra-file").exists()


def test_no_download_on_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(fireside, "home", lambda: tmp_path / "state")
    monkeypatch.setattr(runtime, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    with pytest.raises(SetupError, match="missing or damaged"):
        fireside.spawn(tmp_path, "openai", port=22222)


def test_restart_keeps_pinned_model_including_pre_pin_connections():
    assert runtime.installed_model({}) is runtime.LEGACY_MODEL
    for asset in (runtime.MODEL, runtime.LEGACY_MODEL):
        assert runtime.installed_model({"model_sha": asset.sha}) is asset
    with pytest.raises(SetupError, match="different Fireside version"):
        runtime.installed_model({"model_sha": "unknown"})


def test_plan_quotes_only_missing_verified_assets(tmp_path, monkeypatch):
    from setup_app import plan
    app = tmp_path / "site"
    app.mkdir()
    (app / ".env").write_bytes(b"OPENAI_BASE_URL=x\nOPENAI_MODEL=y\nOPENAI_API_KEY=z\n")
    cache = tmp_path / "cache"
    model = runtime.Asset("https://example.invalid/model", 1, digest(b"x"))
    package = runtime.Asset("https://example.invalid/runtime", 1, digest(b"y"))
    monkeypatch.setattr(plan, "MODEL", model)
    monkeypatch.setattr(plan, "native_runtime", lambda: package)
    connection = inspect_app(app)
    missing = connection.public(cache)
    assert missing["download_mb"] == 1 and not cache.exists()
    cache.mkdir()
    (cache / "model").write_bytes(b"x")
    (cache / "runtime").write_bytes(b"y")
    ready = connection.public(cache)
    assert ready["download_mb"] == 0 and ready["approval"] != missing["approval"]
    (cache / "runtime").write_bytes(b"z")
    damaged = connection.public(cache)
    assert damaged["download_mb"] == 1
    assert damaged["approval"] not in (ready["approval"], missing["approval"])


@pytest.mark.parametrize("damaged", [b"", b"x", b"!" * 43, b"y" * 43])
def test_restart_rejects_malformed_and_changed_keys(tmp_path, monkeypatch, damaged):
    monkeypatch.setattr(fireside, "home", lambda: tmp_path / "state")
    monkeypatch.setattr(fireside, "spawn", lambda *a, **k: pytest.fail("started after a key change"))
    app = tmp_path / "city"
    app.mkdir()
    folder = fireside.working(app.resolve())
    folder.mkdir(parents=True)
    (folder / "gateway.key").write_bytes(damaged)
    data = b"OPENAI_API_KEY=" + b"x" * 43
    (app / ".env").write_bytes(data)
    fireside.save(folder / "receipt.json", {"file": ".env", "after": digest(data)})
    with pytest.raises(SetupError, match="original key"):
        fireside.command(SimpleNamespace(application=app, action="start"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_shared_settings_refused_before_download_or_backup(tmp_path, monkeypatch):
    app = tmp_path / "city"
    app.mkdir()
    path = app / ".env"
    before = b"OPENAI_BASE_URL=x\nOPENAI_MODEL=y\nOPENAI_API_KEY=z\n"
    path.write_bytes(before)
    path.chmod(0o644)
    monkeypatch.setattr(fireside, "spawn", lambda *a, **k: pytest.fail("started before permissions check"))
    with pytest.raises(SetupError, match="other accounts"):
        fireside.apply_local(inspect_app(app), tmp_path / "private")
    assert path.read_bytes() == before and not (tmp_path / "private").exists()

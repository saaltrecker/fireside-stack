"""Offline host readiness checks with real cache hashing and mocked host probes."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from setup_app import preflight, runtime


@pytest.fixture
def host(monkeypatch):
    model = runtime.Asset("https://example.invalid/starter.gguf", 5, hashlib.sha256(b"model").hexdigest())
    package = runtime.Asset("https://example.invalid/runtime-arm64.zip", 3, hashlib.sha256(b"zip").hexdigest())
    gib = preflight.GIB
    probes = SimpleNamespace(total=8 * gib, available=4 * gib, free=2 * gib, disk_paths=[])

    def disk_usage(path):
        probes.disk_paths.append(path)
        return SimpleNamespace(free=probes.free)

    monkeypatch.setattr(preflight, "MODEL", model)
    monkeypatch.setattr(preflight, "native_runtime", lambda: package)
    monkeypatch.setattr(preflight.platform, "system", lambda: "Windows")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(preflight.psutil, "virtual_memory", lambda: probes)
    monkeypatch.setattr(preflight.psutil, "cpu_count", lambda: 12)
    monkeypatch.setattr(preflight.psutil, "sensors_battery", lambda: SimpleNamespace(power_plugged=False))
    monkeypatch.setattr(preflight.shutil, "disk_usage", disk_usage)
    return probes, model, package


def test_missing_cache_is_read_only_and_uses_native_arch(tmp_path, host):
    probes, model, _ = host
    cache = tmp_path / "absent" / "models"
    result = preflight.check_host(cache)

    assert probes.disk_paths == [tmp_path]
    assert not cache.exists()
    assert result == {
        "os": "Windows", "arch": "arm64", "cpu_threads": 12,
        "ram_total_gib": 8.0, "ram_available_gib": 4.0, "ram_required_gib": 2.1,
        "disk_free_gib": 2.0, "disk_required_gib": 0.3, "download_mb": 1,
        "power": "on_battery", "model": model.name, "ready": True, "issues": [],
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_verified_cache_still_needs_scratch_and_corrupt_file_needs_download(tmp_path, host):
    _, model, package = host
    (tmp_path / model.name).write_bytes(b"model")
    (tmp_path / package.name).write_bytes(b"zip")
    ready = preflight.check_host(tmp_path)
    assert ready["download_mb"] == 0
    assert ready["disk_required_gib"] > 0

    (tmp_path / model.name).write_bytes(b"wrong")
    assert preflight.check_host(tmp_path)["download_mb"] == 1


@pytest.mark.parametrize("probe,field", [("available", "ram"), ("free", "disk")])
def test_readiness_boundary_matches_reported_requirement(tmp_path, host, probe, field):
    probes, _, _ = host
    required_gib = preflight.check_host(tmp_path)[f"{field}_required_gib"]
    required_tenths = round(required_gib * 10)
    required_bytes = (required_tenths * preflight.GIB + 9) // 10

    setattr(probes, probe, required_bytes - 1)
    low = preflight.check_host(tmp_path)
    assert not low["ready"] and len(low["issues"]) == 1
    assert f"{required_gib:g} GiB" in low["issues"][0]

    setattr(probes, probe, required_bytes)
    assert preflight.check_host(tmp_path)["ready"]


def test_disk_budget_includes_missing_bytes_with_scratch(tmp_path, host, monkeypatch):
    probes, _, _ = host
    big_model = runtime.Asset("https://example.invalid/large.gguf", preflight.GIB, "unused")
    monkeypatch.setattr(preflight, "MODEL", big_model)
    probes.free = preflight.GIB
    probes.available = 5 * preflight.GIB

    result = preflight.check_host(tmp_path)
    assert result["download_mb"] == 1074
    assert result["disk_required_gib"] == 1.3
    assert not result["ready"] and "cache drive" in result["issues"][0]


def test_unknown_native_host_does_not_report_emulation_arch(tmp_path, host, monkeypatch):
    def unsupported():
        raise runtime.SetupError("No verified runtime")

    monkeypatch.setattr(preflight, "native_runtime", unsupported)
    monkeypatch.setattr(preflight.psutil, "sensors_battery", lambda: None)
    result = preflight.check_host(tmp_path)

    assert result["arch"] is None and result["download_mb"] is None
    assert result["power"] == "unknown"
    assert not result["ready"] and "verified native" in result["issues"][0]


def test_nontechnical_advice_and_details(tmp_path, host):
    probes, _, _ = host
    ready = preflight.check_host(tmp_path)
    assert "enough memory and space" in preflight.guidance(ready)
    probes.free = 0
    storage = preflight.check_host(tmp_path)
    assert "space" in preflight.guidance(storage)
    probes.total = probes.available = preflight.GIB
    small = preflight.check_host(tmp_path)
    assert "another computer" in preflight.guidance(small)
    for measurement in [ready, storage, small]:
        advice = preflight.guidance(measurement)
        assert not any(term in advice.lower() for term in ("gateway", "gib", "ram", "gguf", "cache"))


def test_fallback_measurements_are_separate(tmp_path, host):
    pytest.importorskip("tkinter")
    from setup_app.desktop import computer_details
    result = preflight.check_host(tmp_path)
    text = computer_details(result)
    for term in ("Windows", "arm64", "4.0 GiB free", "2.1 GiB needed", "on battery", "starter.gguf"):
        assert term in text
    assert "gateway" not in text.lower()

"""Read-only host checks for running the local starter alongside a site."""
from __future__ import annotations

import platform
import shutil
from pathlib import Path

import psutil

from .runtime import MODEL, SetupError, native_runtime, verified


GIB = 1024**3
SITE_MEMORY_MARGIN = GIB
SCRATCH_SPACE = 256 * 1024**2


def guidance(host):
    """Keep instructions independent of the wording of diagnostic messages."""
    if host["ready"]:
        return "There is enough memory and space on this computer."
    if not host.get("arch"):
        return "I couldn't find a version of Fireside for this computer. Ask the person who manages the site for help."
    memory = host.get("ram_available_gib")
    disk = host.get("disk_free_gib")
    if memory is not None and memory < host["ram_required_gib"]:
        if host.get("ram_total_gib") is not None and host["ram_total_gib"] < host["ram_required_gib"]:
            return "This computer has too little memory. Ask whether the site can use another computer."
        return "There isn't enough free memory right now. Save your work, close any apps you aren't using and check again."
    if disk is not None and disk < host["disk_required_gib"]:
        return "There isn't enough space to save the files. Ask for help making space on the computer that runs the site."
    return "I couldn't finish checking this computer. Ask the person who manages the site to check access."


def _available_gib(size: int) -> float:
    return (size * 10 // GIB) / 10


def _required_tenths(size: int) -> int:
    return (size * 10 + GIB - 1) // GIB


def check_host(cache: Path, *, verified_missing_bytes: int | None = None) -> dict:
    """Report local readiness without creating the cache or starting a service."""
    issues = []
    ram_required = _required_tenths(MODEL.size + GIB + SITE_MEMORY_MARGIN)
    ram_total = ram_available = None
    try:
        memory = psutil.virtual_memory()
        ram_total = _available_gib(memory.total)
        ram_available = _available_gib(memory.available)
        if memory.available * 10 < ram_required * GIB:
            issues.append(f"Free at least {ram_required / 10:g} GiB of RAM to run Fireside alongside the site. "
                          f"{ram_available:g} GiB is available.")
    except (OSError, psutil.Error):
        issues.append("Could not check available RAM on this computer.")

    # Derive the architecture from the selected native asset. The Python process
    # may itself be translated on Windows ARM or Apple Silicon.
    arch = download_mb = disk_required = None
    try:
        package = native_runtime()
    except (SetupError, AttributeError, OSError):
        issues.append("No verified native Fireside starter is available for this computer.")
    else:
        arch = "arm64" if "-arm64." in package.name else "x86_64"
        missing_bytes = verified_missing_bytes or 0
        for asset in ((package, MODEL) if verified_missing_bytes is None else ()):
            try:
                cached = verified(cache / asset.name, asset)
            except OSError:
                issues.append(f"Could not read the cached file {asset.name}. Check its permissions.")
                cached = False
            if not cached:
                missing_bytes += asset.size
        download_mb = (missing_bytes + 999_999) // 1_000_000
        # A damaged file still consumes space while its replacement downloads.
        # The scratch allowance covers runtime extraction and local process files.
        disk_required = _required_tenths(missing_bytes + SCRATCH_SPACE)

    disk_free = None
    try:
        location = cache.absolute()
        while not location.exists() and location != location.parent:
            location = location.parent
        if not location.is_dir():
            issues.append("Choose a directory for the Fireside model cache.")
        else:
            free = shutil.disk_usage(location).free
            disk_free = _available_gib(free)
            if disk_required is not None and free * 10 < disk_required * GIB:
                issues.append(f"Free at least {disk_required / 10:g} GiB on the model cache drive for "
                              f"downloads and runtime files. {disk_free:g} GiB is free.")
    except OSError:
        issues.append("Could not check free disk space for the Fireside model cache.")

    power = "unknown"
    try:
        battery = psutil.sensors_battery()
        if battery is not None and battery.power_plugged is not None:
            power = "plugged_in" if battery.power_plugged else "on_battery"
    except (AttributeError, OSError, psutil.Error):
        pass

    return {
        "os": platform.system() or "unknown",
        "arch": arch,
        "cpu_threads": psutil.cpu_count(),
        "ram_total_gib": ram_total,
        "ram_available_gib": ram_available,
        "ram_required_gib": ram_required / 10,
        "disk_free_gib": disk_free,
        "disk_required_gib": None if disk_required is None else disk_required / 10,
        "download_mb": download_mb,
        "power": power,
        "model": MODEL.name,
        "ready": not issues,
        "issues": issues,
    }

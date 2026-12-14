"""Build a native executable on Windows, macOS or Linux using PyInstaller 6."""
from pathlib import Path
import sys

import PyInstaller.__main__

def build():
    try:
        import tkinter
        tkinter.Tcl().eval("info patchlevel")
    except (ImportError, RuntimeError) as exc:
        raise SystemExit("Install Tk for this Python before building the desktop package.") from exc
    root = Path(__file__).resolve().parent
    destination = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "build"
    options = [
        "--onefile", "--name", "Fireside", "--log-level", "WARN",
        "--distpath", str(destination / "dist"), "--workpath", str(destination / "work"),
        "--specpath", str(destination / "spec"), "--paths", str(root),
        "--collect-submodules", "tiktoken_ext", "--collect-data", "jsonschema_specifications",
    ]
    for module in ("uvicorn.logging", "uvicorn.loops.asyncio", "uvicorn.protocols.http.h11_impl",
                   "uvicorn.protocols.websockets.websockets_impl", "uvicorn.lifespan.on"):
        options += ["--hidden-import", module]
    for subpath in ("requirements.txt", "setup_app/server", "gateway"):
        source = root / subpath
        files = [source] if source.is_file() else sorted(source.rglob("*"))
        for path in files:
            if path.is_file() and (path.suffix in {".yaml", ".py", ".txt"} or path.name == "Dockerfile"):
                options += ["--add-data", f"{path}:{path.parent.relative_to(root)}"]
    entry = str(root / "fireside.py")
    PyInstaller.__main__.run([*options, entry])
    if sys.platform == "darwin":
        # A separate Finder bundle keeps stdout available on the command-line executable.
        gui = options.copy()
        gui[0] = "--onedir"
        gui[gui.index("--distpath")+1] = str(destination / "desktop")
        gui[gui.index("--workpath")+1] = str(destination / "desktop-work")
        gui[gui.index("--specpath")+1] = str(destination / "desktop-spec")
        PyInstaller.__main__.run([*gui, "--windowed", "--osx-bundle-identifier",
                                  "org.fireside.localai", entry])


if __name__ == "__main__":
    build()

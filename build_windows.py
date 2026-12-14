"""Build the portable Windows installer with Python 3.11 and PyInstaller 6."""
from pathlib import Path
import sys

import PyInstaller.__main__

if __name__ == "__main__":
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
    PyInstaller.__main__.run([*options, str(root / "fireside.py")])

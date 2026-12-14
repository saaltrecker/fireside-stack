"""Compatibility entry point. The build always targets the host OS."""
from build_desktop import build

if __name__ == "__main__":
    build()

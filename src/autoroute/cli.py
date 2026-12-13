"""Unified CLI entrypoint for AutoRoute AI (`autoroute`)."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_cli_script(script_name: str) -> int:
    # Try local repo path first, then installed wheel `cli` package
    script_path = PROJECT_ROOT / "cli" / script_name
    if not script_path.exists():
        try:
            import cli as cli_pkg
            script_path = Path(cli_pkg.__file__).resolve().parent / script_name
        except ImportError:
            pass
    if not script_path.exists():
        print(f"Error: {script_path} not found.", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, str(script_path), *sys.argv[2:]])


def top_entry() -> int:
    return _run_cli_script("dashboard.py")


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "chat"

    if cmd in ("top", "dashboard"):
        return _run_cli_script("dashboard.py")
    if cmd == "doctor":
        return _run_cli_script("doctor.py")
    if cmd == "serve":
        import uvicorn
        from autoroute.core.config import settings

        uvicorn.run("autoroute.api.app:app", host=settings.HOST, port=settings.PORT)
        return 0
    if cmd in ("chat", "run"):
        return _run_cli_script("chat.py")

    print("Usage: autoroute [serve | doctor | top | chat]")
    return 1


if __name__ == "__main__":
    sys.exit(main())
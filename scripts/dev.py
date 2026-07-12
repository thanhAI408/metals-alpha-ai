from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    commands = [
        [
            sys.executable,
            "-m",
            "uvicorn",
            "apps.backend.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--reload",
        ],
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "apps/dashboard/Home.py",
            "--server.port",
            "8501",
        ],
    ]
    processes = [subprocess.Popen(command, cwd=ROOT) for command in commands]

    def shutdown(signum: int, frame: object) -> None:
        del signum, frame
        for process in processes:
            process.terminate()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    exit_code = 0
    try:
        for process in processes:
            exit_code = max(exit_code, process.wait())
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

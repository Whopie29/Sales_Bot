"""Startup script for the Streamlit frontend (http://localhost:8501)."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    app_path = Path(__file__).resolve().parent / "frontend" / "streamlit_app.py"
    print("Starting Streamlit UI at http://localhost:8501")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            "8501",
            "--server.address",
            "localhost",
        ],
        check=True,
    )

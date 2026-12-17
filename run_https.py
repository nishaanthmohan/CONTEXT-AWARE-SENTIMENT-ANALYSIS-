"""Launch the Streamlit dashboard in a hardened local HTTPS environment."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from src.security import ensure_local_tls_certificate, verify_tls_pair

PROJECT_ROOT = Path(__file__).resolve().parent
CERT_PATH = PROJECT_ROOT / "certs" / "localhost.crt"
KEY_PATH = PROJECT_ROOT / "certs" / "localhost.key"
APP_PATH = PROJECT_ROOT / "dashboard" / "app.py"


def build_https_streamlit_command(
    port: int = 8501,
    address: str = "127.0.0.1",
    cert_path: Path = CERT_PATH,
    key_path: Path = KEY_PATH,
) -> list[str]:
    """Build the hardened Streamlit CLI command for local HTTPS execution."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.address",
        address,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--server.enableCORS",
        "true",
        "--server.enableXsrfProtection",
        "true",
        "--server.sslCertFile",
        str(cert_path),
        "--server.sslKeyFile",
        str(key_path),
        "--browser.serverAddress",
        "localhost",
        "--browser.serverPort",
        str(port),
        "--browser.gatherUsageStats",
        "false",
        "--client.showErrorDetails",
        "none",
        "--client.toolbarMode",
        "minimal",
    ]


def main() -> int:
    cert_file, key_file = ensure_local_tls_certificate(CERT_PATH, KEY_PATH)
    if not verify_tls_pair(cert_file, key_file):
        raise RuntimeError("Generated TLS certificate and key failed verification.")

    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")

    cmd = build_https_streamlit_command(cert_path=cert_file, key_path=key_file)
    print(f"Starting LiveStream Audience Sentiment Analytics over HTTPS: https://localhost:8501")
    print(f"TLS Certificate: {cert_file}")
    print("Note: Self-signed local certificates trigger a browser warning on first visit; accept to continue locally.")
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT), env=env)


if __name__ == "__main__":
    raise SystemExit(main())

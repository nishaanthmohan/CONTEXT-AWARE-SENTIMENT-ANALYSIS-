"""Security utilities: local TLS certificate generation, secret redaction, and safe secret loading."""

from __future__ import annotations

import argparse
import ipaddress
import os
import re
import ssl
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

GOOGLE_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
URL_KEY_PARAM_PATTERN = re.compile(r"([?&](?:key|api_key|token)=)([^&\s]+)", re.IGNORECASE)


def sanitize_log_message(message: str, secrets: list[str] | None = None) -> str:
    """Redact API keys and sensitive query parameters from error or log strings."""
    cleaned = str(message)
    if secrets:
        for secret in secrets:
            s = (secret or "").strip()
            if s:
                cleaned = cleaned.replace(s, "[REDACTED]")
    cleaned = GOOGLE_API_KEY_PATTERN.sub("[REDACTED_API_KEY]", cleaned)
    cleaned = URL_KEY_PARAM_PATTERN.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def load_api_key_securely(user_input: str | None = None, st_secrets: Any = None) -> str:
    """Resolve YouTube API key from UI input, environment variable, or optional Streamlit secrets."""
    if user_input and user_input.strip():
        return user_input.strip()

    env_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if env_key:
        return env_key

    if st_secrets is not None:
        try:
            secret_val = st_secrets.get("YOUTUBE_API_KEY", "")
            if isinstance(secret_val, str) and secret_val.strip():
                return secret_val.strip()
        except Exception:
            # Streamlit raises if secrets.toml is absent; fall back cleanly.
            pass

    return ""


def verify_tls_pair(cert_path: str | Path, key_path: str | Path) -> bool:
    """Verify that a certificate and private key form a valid, unexpired TLS server pair."""
    cert_file = Path(cert_path)
    key_file = Path(key_path)
    if not cert_file.is_file() or not key_file.is_file():
        return False

    try:
        cert = x509.load_pem_x509_certificate(cert_file.read_bytes())
        now = datetime.now(timezone.utc)
        if cert.not_valid_after_utc <= now or cert.not_valid_before_utc > now:
            return False

        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
        return True
    except Exception:
        return False


def _restrict_key_permissions(key_path: Path) -> None:
    """Restrict private key file permissions to the current user where supported."""
    if os.name != "nt":
        os.chmod(key_path, 0o600)
        return

    username = os.environ.get("USERNAME", "").strip()
    if not username:
        return
    try:
        subprocess.run(
            ["icacls", str(key_path), "/inheritance:r", "/grant:r", f"{username}:(R,W)"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        pass


def ensure_local_tls_certificate(
    cert_path: str | Path,
    key_path: str | Path,
    hostname: str = "localhost",
    valid_days: int = 365,
    force: bool = False,
) -> tuple[Path, Path]:
    """Generate a self-signed X.509 v3 TLS certificate and private key for local HTTPS."""
    cert_file = Path(cert_path)
    key_file = Path(key_path)

    if not force and verify_tls_pair(cert_file, key_file):
        return cert_file, key_file

    cert_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.parent.mkdir(parents=True, exist_ok=True)

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "LiveStream Sentiment Capstone Local Dev"),
            x509.NameAttribute(NameOID.COMMON_NAME, hostname),
        ]
    )

    now = datetime.now(timezone.utc)
    san_entries: list[x509.GeneralName] = [
        x509.DNSName(hostname),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        x509.IPAddress(ipaddress.IPv6Address("::1")),
    ]
    if hostname != "localhost":
        san_entries.insert(0, x509.DNSName("localhost"))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=max(1, valid_days)))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(private_key=private_key, algorithm=hashes.SHA256())
    )

    key_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)

    key_file.write_bytes(key_bytes)
    _restrict_key_permissions(key_file)
    cert_file.write_bytes(cert_bytes)
    return cert_file, key_file


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate local HTTPS TLS certificate and key.")
    parser.add_argument("--cert", type=Path, default=project_root / "certs" / "localhost.crt")
    parser.add_argument("--key", type=Path, default=project_root / "certs" / "localhost.key")
    parser.add_argument("--hostname", type=str, default="localhost")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--force", action="store_true", help="Regenerate even if valid cert exists.")
    args = parser.parse_args()

    cert_path, key_path = ensure_local_tls_certificate(
        cert_path=args.cert,
        key_path=args.key,
        hostname=args.hostname,
        valid_days=args.days,
        force=args.force,
    )
    print(f"TLS certificate ready: {cert_path}")
    print(f"TLS private key ready: {key_path}")


if __name__ == "__main__":
    main()

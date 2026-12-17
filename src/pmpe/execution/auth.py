"""Request signing for Kalshi's authenticated API (docs.kalshi.com, "API Keys").

Every authenticated request carries three headers:

    KALSHI-ACCESS-KEY        the API key ID
    KALSHI-ACCESS-TIMESTAMP  milliseconds since the epoch (Kalshi rejects clocks more than about 30 s off)
    KALSHI-ACCESS-SIGNATURE  base64(sign(timestamp + METHOD + path)), path from /trade-api/v2, query string removed

RSA keys sign with RSA-PSS, SHA-256, MGF1-SHA-256 and a salt as long as the digest; Ed25519 keys (Kalshi's current
default) sign the same message with Ed25519. The key type is read from the PEM file. Signing uses the
``cryptography`` package (install the ``exec`` extra).

The private key is read once and held only in memory: nothing here prints, logs or writes it, and ``repr`` shows a
key-ID prefix only. A key file inside the repository is refused, so it cannot be committed by accident.
"""
from __future__ import annotations

import base64
import logging
import os
import stat
import time
from pathlib import Path

from ..paths import REPO

__all__ = ["AuthError", "KalshiSigner", "load_signer"]

log = logging.getLogger("pmpe.execution.auth")


class AuthError(RuntimeError):
    """Credentials missing, unreadable, of an unsupported type, or stored somewhere unsafe."""


class KalshiSigner:
    def __init__(self, key_id: str, private_key_pem: bytes):
        try:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
        except ImportError:
            raise AuthError("signing needs the cryptography package: pip install -e .[exec]") from None
        if not key_id or not isinstance(key_id, str):
            raise AuthError("missing Kalshi key ID (KALSHI_KEY_ID)")
        try:
            key = serialization.load_pem_private_key(private_key_pem, password=None)
        except TypeError:
            raise AuthError("the private key is encrypted; use the unencrypted PEM file Kalshi issued") from None
        except ValueError:
            raise AuthError("the private key file is not a PEM private key") from None
        if isinstance(key, rsa.RSAPrivateKey):
            self.kind = "rsa"
        elif isinstance(key, ed25519.Ed25519PrivateKey):
            self.kind = "ed25519"
        else:
            raise AuthError("unsupported key type: Kalshi keys are RSA or Ed25519")
        self.key_id = key_id
        self._key = key

    def sign(self, message: bytes) -> bytes:
        if self.kind == "ed25519":
            return self._key.sign(message)
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding
        return self._key.sign(message, padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                                   salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())

    def public_key(self):
        return self._key.public_key()

    def headers(self, method: str, path: str, ts_ms: int | None = None) -> dict:
        """The three authentication headers; ``path`` starts at /trade-api/v2 (any query string is ignored)."""
        ts = str(int(time.time() * 1000) if ts_ms is None else int(ts_ms))
        sig = self.sign((ts + method.upper() + path.split("?", 1)[0]).encode("utf-8"))
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-TIMESTAMP": ts,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode("ascii")}

    def __repr__(self) -> str:
        return f"KalshiSigner(key_id={self.key_id[:4]}..., kind={self.kind})"


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def load_signer(key_id: str | None, key_path: str | Path | None, repo_root: str | Path = REPO) -> KalshiSigner:
    """A signer from the key ID and PEM path (KALSHI_KEY_ID, KALSHI_PRIVATE_KEY_PATH)."""
    if not key_id or not key_path:
        raise AuthError("set KALSHI_KEY_ID and KALSHI_PRIVATE_KEY_PATH (see .env.example)")
    p = Path(key_path).expanduser()
    if not p.is_file():
        raise AuthError(f"KALSHI_PRIVATE_KEY_PATH does not point to a file: {p}")
    if _inside(p, Path(repo_root)):
        raise AuthError("the private key file is inside the repository; move it outside before using it")
    if os.name == "posix" and p.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        log.warning("private key %s is readable by other users: chmod 600 it", p.name)
    return KalshiSigner(key_id, p.read_bytes())

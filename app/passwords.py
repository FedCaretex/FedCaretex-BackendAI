"""Hash kata sandi PBKDF2-HMAC-SHA256 (stdlib) dengan salt per pengguna.

Format tersimpan: ``pbkdf2_sha256$<iterasi>$<salt hex>$<hash hex>``.
Nilai lama tanpa awalan itu dianggap plaintext warisan: diverifikasi lalu di-upgrade saat login.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets

PREFIX = "pbkdf2_sha256"


def _iters() -> int:
    return int(os.environ.get("PBKDF2_ITERATIONS", "200000"))


def hash_password(password: str, iterations: int | None = None) -> str:
    n = iterations or _iters()
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, n)
    return f"{PREFIX}${n}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> tuple[bool, bool]:
    """Kembalikan (cocok, perlu_upgrade)."""
    if stored.startswith(PREFIX + "$"):
        try:
            _, n, salt_hex, hash_hex = stored.split("$")
            dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(n))
        except (ValueError, TypeError):
            return False, False
        return hmac.compare_digest(dk.hex(), hash_hex), int(n) < _iters()
    # plaintext warisan
    return hmac.compare_digest(password.encode(), stored.encode()), True

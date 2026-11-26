"""Dependensi keamanan FastAPI: token pengguna, token admin, dan pembatas laju.

Mode ``APP_ENV=dev`` (bawaan) mempertahankan perilaku demo: /predict, /history, /fl/aggregate
dan lainnya terbuka, kecuali ADMIN_TOKEN diisi. Mode ``APP_ENV=prod`` mewajibkan:
  - Bearer token pengguna untuk /predict dan /history (pengguna hanya melihat riwayatnya),
  - header X-Admin-Token untuk /fl/aggregate, /fl/history, /fl/anomalies,
  - /dataset/random dinonaktifkan.
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, Header, HTTPException, Request

from app.config import load_settings
from app.store import store


def _bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def current_user(authorization: str | None = Header(default=None)) -> dict | None:
    """Pengguna dari header Authorization: Bearer <token>, atau None bila tidak ada/tidak valid."""
    token = _bearer(authorization)
    if not token:
        return None
    return store.user_for_token(token, load_settings().token_ttl_hours)


def require_user(user: dict | None = Depends(current_user)) -> dict:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Token tidak ada atau kedaluwarsa",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    s = load_settings()
    if s.admin_token:
        if not x_admin_token:
            raise HTTPException(status_code=401, detail="Header X-Admin-Token diperlukan")
        if not hmac.compare_digest(x_admin_token, s.admin_token):
            raise HTTPException(status_code=403, detail="X-Admin-Token salah")
    elif s.is_prod:  # tidak seharusnya terjadi: validate_settings menolak start
        raise HTTPException(status_code=503, detail="ADMIN_TOKEN belum dikonfigurasi")


class RateLimiter:
    """Jendela geser 60 detik per (scope, IP). In-memory, per proses (bukan terdistribusi)."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, scope: str, ip: str, limit: int) -> int | None:
        """None bila lolos; selain itu detik tunggu (Retry-After)."""
        if limit <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            q = self._hits[(scope, ip)]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= limit:
                return max(1, int(60 - (now - q[0])) + 1)
            q.append(now)
        return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def rate_limit(scope: str):
    def dep(request: Request) -> None:
        ip = request.client.host if request.client else "unknown"
        wait = limiter.check(scope, ip, load_settings().rate_limit_per_min)
        if wait is not None:
            raise HTTPException(
                status_code=429,
                detail="Terlalu banyak permintaan, coba lagi sebentar",
                headers={"Retry-After": str(wait)},
            )

    return dep


def reset_rate_limits() -> None:
    limiter.reset()

"""Konfigurasi backend dari environment variable.

Dibaca lewat `load_settings()` (bukan saat import) supaya tes / skrip bisa
menimpa nilai env sebelum koordinator FL dibuat.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
    load_dotenv(".env.local", override=True)
except ImportError:
    pass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Data evaluasi server + data bootstrap (None -> data SINTETIS)
    dataset_csv: str | None
    seed: int
    # Ledger: "simulated" (hash-chain in-memory) | "evm" (AuditTrail.sol via web3 / Optimism L2)
    ledger: str
    ledger_rpc_url: str | None
    # Protokol FL
    min_clients: int  # update diterima per ronde sebelum agregasi otomatis
    bootstrap_rounds: int  # ronde FL simulasi saat start (0 = model acak)
    bootstrap_clients: int
    algo: str  # "fedavg" | "fedprox" (dikirim ke klien)
    prox_mu: float
    local_epochs: int
    lr: float
    batch_size: int
    # Differential Privacy (diterapkan DI KLIEN; server hanya mengumumkan parameternya)
    dp_enabled: bool
    clip_norm: float
    noise_multiplier: float
    dp_delta: float
    # Kategori risiko. Bila calibrate_thresholds, batas dihitung di data validasi
    # (recall >= target_recall); risk_low/risk_high hanya cadangan/placeholder.
    risk_low: float
    risk_high: float
    calibrate_thresholds: bool
    target_recall: float
    # Agregasi (fedavg = sama dengan eksperimen; trimmed_mean/median = opsi robust)
    aggregator: str
    agg_trim_ratio: float
    max_examples: int  # batas bobot klaim num_examples per klien (0 = tanpa batas)
    # Keamanan & operasional
    app_env: str  # "dev" (demo, endpoint terbuka) | "prod" (admin & prediksi butuh token)
    admin_token: str | None
    database_url: str
    cors_origins: tuple[str, ...]
    token_ttl_hours: float
    rate_limit_per_min: int  # 0 = nonaktif
    # Optimism L2 / Public EVM (opsional; kosong = auto-deploy / local unlocked account)
    ledger_contract_address: str | None = None
    ledger_private_key: str | None = None
    ledger_optimized: bool = False

    @property
    def is_prod(self) -> bool:
        return self.app_env == "prod"

    def public(self) -> dict:
        """Konfigurasi yang aman ditampilkan di /fl/status (tanpa rahasia)."""
        d = asdict(self)
        for k in ("admin_token", "database_url", "ledger_private_key"):
            d.pop(k, None)
        if self.is_prod:
            for k in ("dataset_csv", "ledger_rpc_url", "cors_origins"):
                d.pop(k, None)
        return d


def load_settings() -> Settings:
    csv = _env("DATASET_CSV", "").strip() or None
    rpc = _env("LEDGER_RPC_URL", "").strip() or None
    return Settings(
        dataset_csv=csv,
        seed=int(_env("FL_SEED", "0")),
        ledger=_env("LEDGER", "simulated").strip().lower(),
        ledger_rpc_url=rpc,
        min_clients=int(_env("FL_MIN_CLIENTS", "3")),
        bootstrap_rounds=int(_env("FL_BOOTSTRAP_ROUNDS", "10")),
        bootstrap_clients=int(_env("FL_BOOTSTRAP_CLIENTS", "5")),
        algo=_env("FL_ALGO", "fedavg").strip().lower(),
        prox_mu=float(_env("FL_PROX_MU", "0.01")),
        local_epochs=int(_env("FL_LOCAL_EPOCHS", "2")),
        lr=float(_env("FL_LR", "0.05")),
        batch_size=int(_env("FL_BATCH_SIZE", "64")),
        dp_enabled=_bool("DP_ENABLED", True),
        clip_norm=float(_env("DP_CLIP_NORM", "0.1")),
        noise_multiplier=float(_env("DP_NOISE_MULTIPLIER", "1.0")),
        dp_delta=float(_env("DP_DELTA", "1e-5")),
        risk_low=float(_env("RISK_LOW", "0.3")),
        risk_high=float(_env("RISK_HIGH", "0.6")),
        calibrate_thresholds=_bool("CALIBRATE_THRESHOLDS", True),
        target_recall=float(_env("TARGET_RECALL", "0.90")),
        aggregator=_env("AGGREGATOR", "fedavg").strip().lower(),
        agg_trim_ratio=float(_env("AGG_TRIM_RATIO", "0.2")),
        max_examples=int(_env("MAX_EXAMPLES_PER_CLIENT", "0")),
        app_env=_env("APP_ENV", "dev").strip().lower(),
        admin_token=_env("ADMIN_TOKEN", "").strip() or None,
        database_url=_env("DATABASE_URL", "sqlite:///data/fedcaretex.db"),
        cors_origins=tuple(
            o.strip() for o in _env("CORS_ORIGINS", "*").split(",") if o.strip()
        ),
        token_ttl_hours=float(_env("TOKEN_TTL_HOURS", "168")),
        rate_limit_per_min=int(_env("RATE_LIMIT_PER_MIN", "30")),
        ledger_contract_address=_env("LEDGER_CONTRACT_ADDRESS", "").strip() or None,
        ledger_private_key=_env("LEDGER_PRIVATE_KEY", "").strip() or None,
        ledger_optimized=_bool("LEDGER_OPTIMIZED", False),
    )


def validate_settings(s: Settings) -> None:
    """Gagal cepat (saat start) bila konfigurasi tidak aman / tidak valid."""
    if s.app_env not in ("dev", "prod"):
        raise ValueError("APP_ENV harus 'dev' atau 'prod'")
    if s.is_prod and not s.admin_token:
        raise ValueError("APP_ENV=prod mewajibkan ADMIN_TOKEN")
    if s.is_prod and s.admin_token and len(s.admin_token) < 16:
        raise ValueError("ADMIN_TOKEN minimal 16 karakter")
    if s.aggregator not in ("fedavg", "trimmed_mean", "median", "flame"):
        raise ValueError("AGGREGATOR harus fedavg | trimmed_mean | median | flame")
    if not 0.0 <= s.agg_trim_ratio < 0.5:
        raise ValueError("AGG_TRIM_RATIO harus di [0, 0.5)")
    if not 0.0 < s.target_recall <= 1.0:
        raise ValueError("TARGET_RECALL harus di (0, 1]")

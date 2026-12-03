"""Penyimpanan akun, token, dan riwayat prediksi (SQLite lewat SQLAlchemy).

Kata sandi di-hash (PBKDF2), token punya masa berlaku, dan database dapat dipindah lewat
DATABASE_URL. State model FL / ledger TIDAK disimpan di sini (in-memory di koordinator).
"""

from __future__ import annotations

import secrets
import time
import uuid
from pathlib import Path
from typing import List, Optional

from sqlalchemy import Column, Float, ForeignKey, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import load_settings
from app.passwords import hash_password, verify_password

Base = declarative_base()


class UserModel(Base):
    __tablename__ = "users"
    user_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password = Column(String, nullable=False)  # hash PBKDF2 (atau plaintext warisan, di-upgrade)


class TokenModel(Base):
    __tablename__ = "tokens"
    token = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.user_id"), nullable=False)
    created_at = Column(Float, nullable=False, default=time.time)


class HistoryModel(Base):
    __tablename__ = "history"
    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.user_id"), index=True, nullable=False)
    timestamp = Column(Float, nullable=False)
    category = Column(String, nullable=False)
    risk_score = Column(Float, nullable=False)
    probability = Column(Float, nullable=False)
    top_feature = Column(String, nullable=False)
    model_version = Column(Integer, nullable=False)


class WearableSummaryModel(Base):
    __tablename__ = "wearable_summaries"
    user_id = Column(String, primary_key=True)
    blood_glucose_mg_dl = Column(Float, nullable=False, default=0.0)
    heart_rate_bpm = Column(Integer, nullable=False, default=0)
    sleep_hours = Column(Float, nullable=False, default=0.0)
    bmi = Column(Float, nullable=False, default=0.0)
    steps = Column(Integer, nullable=False, default=0)
    spo2_pct = Column(Integer, nullable=False, default=0)
    hypertension_hint = Column(Integer, nullable=False, default=0)
    source_name = Column(String, nullable=False, default="Open Wearables")
    updated_at = Column(Float, nullable=False, default=time.time)


class SqliteStore:
    def __init__(self, db_url: Optional[str] = None, seed_demo: Optional[bool] = None):
        s = load_settings()
        db_url = (db_url or s.database_url).strip()
        if db_url.startswith("postgres://"):
            db_url = "postgresql+psycopg://" + db_url.removeprefix("postgres://")
        elif db_url.startswith("postgresql://"):
            db_url = "postgresql+psycopg://" + db_url.removeprefix("postgresql://")
        if db_url.startswith("sqlite:///") and ":memory:" not in db_url:
            Path(db_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        if db_url.startswith("sqlite"):
            # SQLite: satu file lokal (dev/tes); izinkan akses lintas thread FastAPI.
            self.engine = create_engine(db_url, connect_args={"check_same_thread": False})
        else:
            # PostgreSQL (Docker / cloud), mis. postgresql+psycopg://user:pass@db:5432/fedcaretex
            # pool_pre_ping: koneksi yang diputus server DB otomatis diganti.
            self.engine = create_engine(db_url, pool_pre_ping=True, pool_size=5, max_overflow=10)
        Base.metadata.create_all(bind=self.engine)
        self._migrate()
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        if seed_demo if seed_demo is not None else not s.is_prod:
            self._seed_demo_user()

    # ------------------------------------------------------------------ setup
    def _migrate(self) -> None:
        """Tambah kolom baru pada database lama (create_all tidak mengubah tabel yang ada)."""
        cols = {c["name"] for c in inspect(self.engine).get_columns("tokens")}
        if "created_at" not in cols:
            with self.engine.begin() as conn:
                conn.execute(
                    text(f"ALTER TABLE tokens ADD COLUMN created_at FLOAT DEFAULT {time.time()}")
                )

    def _seed_demo_user(self) -> None:
        with self.SessionLocal() as db:
            if not db.query(UserModel).filter(UserModel.email == "demo@fedcaretex.ai").first():
                db.add(
                    UserModel(
                        user_id="demo-user",
                        name="Demo",
                        email="demo@fedcaretex.ai",
                        password=hash_password("demo123"),
                    )
                )
                db.commit()

    # ------------------------------------------------------------------- akun
    def register(self, name: str, email: str, password: str) -> dict:
        key = email.lower().strip()
        with self.SessionLocal() as db:
            if db.query(UserModel).filter(UserModel.email == key).first():
                raise ValueError("Email sudah terdaftar")
            user_id = str(uuid.uuid4())
            db.add(
                UserModel(
                    user_id=user_id,
                    name=name.strip(),
                    email=key,
                    password=hash_password(password),
                )
            )
            db.commit()
            return {"user_id": user_id, "name": name.strip(), "email": key}

    def login(self, email: str, password: str) -> dict:
        with self.SessionLocal() as db:
            user = db.query(UserModel).filter(UserModel.email == email.lower().strip()).first()
            ok, upgrade = verify_password(password, user.password) if user else (False, False)
            if not user or not ok:
                raise ValueError("Email atau kata sandi salah")
            if upgrade:
                user.password = hash_password(password)
            token = secrets.token_hex(24)
            db.add(TokenModel(token=token, user_id=user.user_id, created_at=time.time()))
            db.commit()
            return {
                "user_id": user.user_id,
                "name": user.name,
                "email": user.email,
                "access_token": token,
            }

    def oauth_login(self, email: str, name: str, photo_url: Optional[str] = None) -> dict:
        """Masuk atau buat akun otomatis melalui Google / Apple OAuth."""
        key = email.lower().strip()
        clean_name = name.strip() or key.split("@")[0]
        with self.SessionLocal() as db:
            user = db.query(UserModel).filter(UserModel.email == key).first()
            if not user:
                user_id = str(uuid.uuid4())
                user = UserModel(
                    user_id=user_id,
                    name=clean_name,
                    email=key,
                    password=hash_password(secrets.token_urlsafe(24)),
                )
                db.add(user)
                db.flush()
            token = secrets.token_hex(24)
            db.add(TokenModel(token=token, user_id=user.user_id, created_at=time.time()))
            db.commit()
            return {
                "user_id": user.user_id,
                "name": user.name,
                "email": user.email,
                "access_token": token,
                "photo_url": photo_url,
            }

    def user_for_token(self, token: str, ttl_hours: float) -> Optional[dict]:
        """Pengguna pemilik token, atau None bila tidak ada / kedaluwarsa (token dihapus)."""
        with self.SessionLocal() as db:
            t = db.query(TokenModel).filter(TokenModel.token == token).first()
            if not t:
                return None
            if ttl_hours > 0 and time.time() - float(t.created_at or 0) > ttl_hours * 3600:
                db.delete(t)
                db.commit()
                return None
            user = db.query(UserModel).filter(UserModel.user_id == t.user_id).first()
            return {"user_id": user.user_id, "name": user.name, "email": user.email} if user else None

    def revoke_token(self, token: str) -> bool:
        with self.SessionLocal() as db:
            t = db.query(TokenModel).filter(TokenModel.token == token).first()
            if not t:
                return False
            db.delete(t)
            db.commit()
            return True

    # --------------------------------------------------------------- riwayat
    def add_history(self, item: dict) -> None:
        with self.SessionLocal() as db:
            db.add(
                HistoryModel(
                    id=item["id"],
                    user_id=item["user_id"],
                    timestamp=item["timestamp"],
                    category=item["category"],
                    risk_score=item["risk_score"],
                    probability=item["probability"],
                    top_feature=item["top_feature"],
                    model_version=item["model_version"],
                )
            )
            db.commit()

    def get_history(self, user_id: str) -> List[dict]:
        with self.SessionLocal() as db:
            records = (
                db.query(HistoryModel)
                .filter(HistoryModel.user_id == user_id)
                .order_by(HistoryModel.timestamp.desc())
                .all()
            )
            return [
                {
                    "id": r.id,
                    "user_id": r.user_id,
                    "timestamp": r.timestamp,
                    "category": r.category,
                    "risk_score": r.risk_score,
                    "probability": r.probability,
                    "top_feature": r.top_feature,
                    "model_version": r.model_version,
                }
                for r in records
            ]


store = SqliteStore()

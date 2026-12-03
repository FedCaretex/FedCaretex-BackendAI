"""Router Open Wearables Unified API terintegrasi langsung di FedCaretex-BackendAI.

Menyediakan endpoint kompatibel Open Wearables:
- GET  /api/v1/users/{user_id}/summaries/daily   -> Ambil ringkasan biometrik harian terbaru
- POST /api/v1/users/{user_id}/summaries/daily   -> Simpan/sinkronkan data dari Health Connect / Apple Health / BLE
- GET  /api/v1/oauth/{provider_id}/authorize     -> Informasi koneksi OAuth provider (Garmin, Oura, Whoop, Polar)
"""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.store import WearableSummaryModel, store

router = APIRouter(prefix="/api/v1", tags=["open-wearables"])


class WearableSummaryUpsert(BaseModel):
    blood_glucose_mg_dl: float = Field(ge=0, le=600)
    heart_rate_bpm: int = Field(ge=0, le=260, default=0)
    sleep_hours: float = Field(ge=0, le=24, default=0.0)
    bmi: float = Field(ge=0, le=100, default=0.0)
    steps: int = Field(ge=0, le=200000, default=0)
    spo2_pct: int = Field(ge=0, le=100, default=0)
    hypertension_hint: bool = False
    source_name: str = Field(default="Open Wearables", max_length=120)


@router.get("/users/{user_id}/summaries/daily")
def get_daily_summary(user_id: str):
    with store.SessionLocal() as db:
        row: Optional[WearableSummaryModel] = (
            db.query(WearableSummaryModel)
            .filter(WearableSummaryModel.user_id == user_id)
            .first()
        )
        if not row:
            raise HTTPException(
                status_code=404,
                detail="Belum ada data wearable tersimpan untuk pengguna ini.",
            )
        return {
            "user_id": row.user_id,
            "blood_glucose_mg_dl": row.blood_glucose_mg_dl,
            "heart_rate_bpm": row.heart_rate_bpm,
            "sleep_hours": row.sleep_hours,
            "bmi": row.bmi,
            "steps": row.steps,
            "spo2_pct": row.spo2_pct,
            "hypertension_hint": bool(row.hypertension_hint),
            "source_name": row.source_name,
            "updated_at": row.updated_at,
        }


@router.post("/users/{user_id}/summaries/daily")
def upsert_daily_summary(user_id: str, body: WearableSummaryUpsert):
    now = time.time()
    with store.SessionLocal() as db:
        row = (
            db.query(WearableSummaryModel)
            .filter(WearableSummaryModel.user_id == user_id)
            .first()
        )
        if not row:
            row = WearableSummaryModel(user_id=user_id)
            db.add(row)
        row.blood_glucose_mg_dl = body.blood_glucose_mg_dl
        row.heart_rate_bpm = body.heart_rate_bpm
        row.sleep_hours = body.sleep_hours
        row.bmi = body.bmi
        row.steps = body.steps
        row.spo2_pct = body.spo2_pct
        row.hypertension_hint = 1 if body.hypertension_hint else 0
        row.source_name = body.source_name
        row.updated_at = now
        db.commit()
    return {
        "status": "saved",
        "user_id": user_id,
        "updated_at": now,
    }


@router.get("/oauth/{provider_id}/authorize")
def oauth_provider_info(provider_id: str):
    supported = {
        "garmin": "Garmin Connect",
        "oura": "Oura Ring",
        "whoop": "WHOOP",
        "polar": "Polar Flow",
        "health_connect": "Android Health Connect (OS Native)",
        "apple_health": "Apple HealthKit (OS Native)",
    }
    key = provider_id.lower().strip()
    if key not in supported:
        raise HTTPException(status_code=404, detail=f"Provider '{provider_id}' tidak dikenali.")
    return {
        "provider": key,
        "display_name": supported[key],
        "mode": "os_native" if key in ("health_connect", "apple_health") else "oauth2",
        "status": "ready",
    }

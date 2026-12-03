"""
===================================================================================
ROUTER ENDPOINT PREDIKSI RISIKO DIABETES (app/routers/predict.py)
===================================================================================
Modul ini menyediakan endpoint HTTP POST '/api/v1/predict' bagi aplikasi mobile
atau web dashboard untuk melakukan inferensi prediksi risiko Diabetes Melitus Tipe 2.

ALUR PROSES ENDPOINT:
1. Validasi Body Permintaan: Memastikan 8 fitur klinis sesuai skema PredictRequest.
2. Manajemen Identitas Pengguna:
   - Mode Produksi (prod): Wajib menyertakan token JWT Bearer yang valid.
   - Mode Pengembangan (dev): Fleksibel, mendukung mode tamu atau akun demo ('demo-user').
3. Pengeksekusian Layanan Inferensi: Memanggil predict_service.predict().
4. Penyimpanan Riwayat Prediksi: Menyimpan ringkasan skor dan fitur teratas ke SQLite.
5. Pemformatan Respons: Mengembalikan pesan empati berdasarkan kategori risiko (TONE).
===================================================================================
"""

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException

from app.config import load_settings
from app.schemas import PredictRequest, PredictResponse, WhatIfRequest, WhatIfResponse
from app.security import current_user
from app.services.predict_service import predict as run_predict
from app.services.predict_service import predict_what_if as run_predict_what_if
from app.store import store

# Inisialisasi router dengan tag 'predict' untuk dokumentasi OpenAPI / Swagger UI
router = APIRouter(tags=["predict"])

# Pesan komunikasi empati yang disesuaikan dengan tingkat risiko klinis pasien
TONE = {
    "Rendah": "Hasil ini menunjukkan risiko yang masih terkelola. Tetap jaga kebiasaan sehat.",
    "Sedang": "Ada beberapa tanda yang perlu diwaspadai. Ini bukan diagnosis, tapi layak dipantau.",
    "Tinggi": "Skor lebih tinggi dari biasanya. Segera konsultasikan ke tenaga kesehatan, jangan panik.",
}


@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, user: dict | None = Depends(current_user)):
    """
    Endpoint utama inferensi prediksi risiko Diabetes Melitus Tipe 2.
    Menerima data klinis pasien, menghitung skor risiko, nilai atribusi SHAP, dan saran medis.
    """
    # 1. Ekstrak data payload masukan
    payload = body.model_dump()
    body_uid = payload.pop("user_id")
    
    # 2. Penanganan otentikasi berdasarkan mode lingkungan (dev vs prod)
    if load_settings().is_prod:
        # Pada mode produksi, identitas pengguna wajib diverifikasi via Authorization Bearer Token
        if user is None:
            raise HTTPException(status_code=401, detail="Token autentikasi diperlukan pada mode produksi")
        user_id = user["user_id"]
    else:
        # Pada mode pengembangan: dukung pengujian cepat via Swagger UI / mode tamu
        if not user and (not body_uid or body_uid == "string"):
            user_id = "demo-user"
        else:
            user_id = user["user_id"] if user else body_uid
            
    # 3. Jalankan logika inferensi, kalkulasi SHAP, dan rekomendasi
    out = run_predict(payload)
    
    # 4. Simpan riwayat skrining ke database SQLite lokal
    store.add_history(
        {
            "id": str(uuid.uuid4()),
            "user_id": user_id,
            "timestamp": time.time(),
            "category": out["category"],
            "risk_score": out["risk_score"],
            "probability": out["probability"],
            "top_feature": out["shap_breakdown"][0]["label"],
            "model_version": out["model_version"],
        }
    )
    
    # 5. Kembalikan respons terstruktur lengkap dengan pesan empati
    return PredictResponse(message=TONE[out["category"]], **out)

@router.post("/predict/what-if", response_model=WhatIfResponse)
def predict_what_if_endpoint(body: WhatIfRequest):
    out = run_predict_what_if(body.baseline.model_dump(), body.changes)
    scen = out.pop("scenario")
    return WhatIfResponse(
        scenario=PredictResponse(message=TONE[scen["category"]], **scen),
        **out,
    )
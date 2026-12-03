"""
===================================================================================
ENTRY POINT APLIKASI WEB API FASTAPI (app/main.py)
===================================================================================
File ini merupakan titik masuk utama (*main application entry point*) untuk server backend.
Mengatur inisialisasi aplikasi FastAPI, middleware Cross-Origin Resource Sharing (CORS),
manajemen siklus hidup aplikasi (*lifespan events*), dan pendaftaran seluruh sub-router API.

FITUR UTAMA:
- Lifespan Inisialisasi: Memvalidasi konfigurasi .env dan membangun koordinator FL
  (memuat dataset, inisialisasi ledger, dan bootstrap model) sebelum menerima HTTP request.
- CORS Middleware: Mengizinkan komunikasi lintas domain dengan aplikasi Flutter dan web dashboard.
- Router Mounting: Memasang 6 sub-router endpoint (auth, predict, fl, audit, history, dataset).
- Health Check: Endpoint root ('/') untuk memantau status operasional dan versi model.
===================================================================================
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import load_settings, validate_settings
from app.routers import audit, auth, dataset, fl, history, predict, wearables
from app.services.fl_service import get_coordinator


@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    Manajer siklus hidup (lifespan) aplikasi:
    1. Validasi konfigurasi lingkungan (gagal cepat / fail-fast bila parameter tidak aman).
    2. Inisialisasi koordinator FL (memuat data, menyiapkan smart contract ledger, bootstrap FL)
       sehingga endpoint prediksi langsung siap digunakan tanpa cold-start lag.
    """
    validate_settings(load_settings())
    get_coordinator()
    yield
    # Kode pembersihan sumber daya saat server dimatikan dapat diletakkan di sini bila diperlukan.


# Inisialisasi instance utama FastAPI
app = FastAPI(
    title="FedCaretex Diabetes AI",
    description=(
        "Gateway Federated Learning (FedAvg/FedProx) + Differential Privacy + audit trail "
        "blockchain + SHAP eksak untuk deteksi dini risiko Diabetes Mellitus Tipe 2."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

# Konfigurasi Cross-Origin Resource Sharing (CORS)
_origins = list(load_settings().cors_origins) or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials="*" not in _origins,  # Spesifikasi CORS melarang '*' jika credentials diizinkan
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pendaftaran seluruh modul router API ke dalam aplikasi
app.include_router(auth.router)       # Endpoint autentikasi pengguna (register, login, me, logout)
app.include_router(predict.router)    # Endpoint inferensi prediksi klinis & penjelasan SHAP
app.include_router(fl.router)         # Endpoint protokol Federated Learning & distribusi model
app.include_router(audit.router)      # Endpoint verifikasi integritas audit trail blockchain
app.include_router(history.router)    # Endpoint pengelolaan riwayat hasil skrining pasien
app.include_router(dataset.router)    # Endpoint informasi statistik deskriptif dataset
app.include_router(wearables.router)  # Endpoint Open Wearables Unified API terpadu


@app.get("/")
@app.get("/health")
def health():
    """
    Endpoint health check untuk memverifikasi kesiapan server backend.
    Mengembalikan status layanan, nomor ronde aktif, jenis ledger, dan tautan Swagger docs.
    """
    c = get_coordinator()
    return {
        "status": "ok",
        "service": "diabetes-risk-ai",
        "round_id": c.round,
        "ledger": c.ledger.kind,
        "env": c.s.app_env,
        "data_source": c.data_source,
        "docs": "/docs",
    }

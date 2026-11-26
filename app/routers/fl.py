"""
===================================================================================
ROUTER ENDPOINT FEDERATED LEARNING & SINKRONISASI GAWAI (app/routers/fl.py)
===================================================================================
Modul ini mengelola seluruh antarmuka protokol komunikasi Federated Learning
antara gawai mobile klien (Flutter) dan server koordinator backend.

DAFTAR ENDPOINT UTAMA:
1. POST /fl/register-client : Mendaftarkan Public Key Ed25519 gawai klien.
2. GET  /fl/global-model    : Mengunduh model global terbaru, format FLM1 base64,
                              baseline SHAP, dan ambang risiko untuk inferensi on-device.
3. POST /fl/submit-update   : Mengunggah pembaruan lokal klien yang telah diberi derau
                              DP beserta bukti tanda tangan kriptografis.
4. POST /fl/aggregate       : Memaksa eksekusi agregasi ronde (khusus role admin/demo).
5. GET  /fl/status          : Memantau ronde aktif, jumlah update diterima, dan versi model.
6. GET  /fl/anomalies       : Memeriksa daftar pembaruan yang ditolak karena pelanggaran integritas.
7. GET  /fl/thresholds      : Mengambil nilai ambang kalibrasi risiko (Rendah/Sedang/Tinggi).
===================================================================================
"""

from fastapi import APIRouter, Depends, HTTPException

from app.schemas import (
    FlSubmitRequest,
    FlSubmitResponse,
    GlobalModelResponse,
    RegisterClientRequest,
    RegisterClientResponse,
)
from app.security import rate_limit, require_admin
from app.services.fl_service import FLError, get_coordinator

# Inisialisasi router dengan awalan path '/fl'
router = APIRouter(prefix="/fl", tags=["federated-learning"])


def _http(e: FLError) -> HTTPException:
    """Helper untuk mengonversi exception FLError menjadi format respons HTTPException standar."""
    return HTTPException(status_code=e.status, detail={"code": e.code, "message": e.detail})


@router.post(
    "/register-client",
    response_model=RegisterClientResponse,
    dependencies=[Depends(rate_limit("register-client"))],
)
def register_client(body: RegisterClientRequest):
    """
    Mendaftarkan gawai mobile klien ke server koordinator FL.
    Menerima Public Key Ed25519 klien dan mengembalikan pseudonim client_id (hash SHA-256).
    """
    try:
        return RegisterClientResponse(client_id=get_coordinator().register_client(body.public_key))
    except FLError as e:
        raise _http(e) from e


@router.get("/global-model", response_model=GlobalModelResponse)
def global_model():
    """
    Menyediakan snapshot model global terkini untuk diunduh oleh gawai mobile.
    
    Data yang dikembalikan:
      - params_b64: Bobot model dalam format biner FLM1 yang di-encode base64
      - hash: Hash SHA-256 resmi dari model global
      - ledger_verified: Bukti keabsahan pencatatan di blockchain
      - shap_baseline: Rata-rata fitur populasi (15 nilai) untuk kalkulasi SHAP di smartphone
      - risk_thresholds: Ambang batas kategori risiko hasil kalibrasi validasi
    """
    return get_coordinator().global_model()


@router.post("/submit-update", response_model=FlSubmitResponse)
def submit_update(body: FlSubmitRequest):
    """
    Menerima kiriman hasil pelatihan lokal dari gawai mobile klien.
    
    Verifikasi yang dilakukan koordinator:
      1. Klien telah terdaftar sebelumnya.
      2. Ronde yang dikirim cocok dengan ronde yang sedang berjalan.
      3. Hash payload yang diterima persis sama dengan claimed_hash.
      4. Tanda tangan digital Ed25519 valid atas komitmen (round_id || hash).
      5. Hash berhasil dicatat ke smart contract blockchain.
    """
    try:
        return get_coordinator().submit_update(
            client_id_hex=body.client_id,
            round_id=body.round_id,
            num_examples=body.num_examples,
            payload_b64=body.payload_b64,
            claimed_hash=body.hash,
            signature_hex=body.signature,
        )
    except FLError as e:
        raise _http(e) from e


@router.post("/aggregate", dependencies=[Depends(require_admin)])
def aggregate_now():
    """Memaksa agregasi ronde berjalan seketika (berguna untuk simulasi demo cepat tanpa menunggu kuorum)."""
    try:
        return get_coordinator().aggregate()
    except FLError as e:
        raise _http(e) from e


@router.get("/status")
def status():
    """Mengembalikan status langsung koordinator FL (ronde berjalan, model_version, jumlah klien pending)."""
    return get_coordinator().status()


@router.get("/history", dependencies=[Depends(require_admin)])
def history():
    """Mengembalikan histori metrik akurasi, F1, dan AUC model global dari ronde 1 hingga ronde akhir."""
    return get_coordinator().history


@router.get("/anomalies", dependencies=[Depends(require_admin)])
def anomalies():
    """
    Mengembalikan log audit keamanan berisi update yang ditolak server beserta alasannya
    (misal: tanda tangan tidak sah, ronde kedaluwarsa, percobaan pengiriman ganda).
    """
    return get_coordinator().anomalies


@router.get("/thresholds")
def thresholds():
    """Mengembalikan informasi ambang batas kategori risiko hasil kalibrasi pada set validasi."""
    return get_coordinator().thresholds_info()

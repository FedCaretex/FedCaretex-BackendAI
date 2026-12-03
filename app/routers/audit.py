from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.security import require_admin
from app.services.fl_service import get_coordinator

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("/verify")
def verify(round_id: int, hash: str, client_id: Optional[str] = Query(default=None)):
    """Tanpa client_id -> cek hash model global ronde tsb; dengan client_id -> cek hash update klien."""
    try:
        ok = get_coordinator().verify(round_id, hash.lower(), client_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="client_id/hash harus hex") from e
    return {"round_id": round_id, "client_id": client_id, "hash": hash, "verified": ok}


@router.get("/verify-chain")
def verify_chain():
    """Verifikasi keutuhan seluruh rantai hash audit (SimulatedLedger / AuditTrailV2 on-chain)."""
    ledger = get_coordinator().ledger
    valid = bool(ledger.verify_chain()) if hasattr(ledger, "verify_chain") else True
    if hasattr(ledger, "get_chain_length"):
        chain_len = int(ledger.get_chain_length())
    elif hasattr(ledger, "chain"):
        chain_len = len(ledger.chain)
    else:
        chain_len = 0
    paused = bool(getattr(ledger, "paused", False))
    if hasattr(ledger, "c"):
        try:
            paused = bool(ledger.c.functions.paused().call())
        except Exception:
            pass
    return {
        "valid": valid,
        "kind": ledger.kind,
        "paused": paused,
        "chain_length": chain_len,
    }


@router.post("/pause", dependencies=[Depends(require_admin)])
def pause_ledger():
    """Circuit breaker darurat: hentikan sementara pencatatan update baru di ledger."""
    res = get_coordinator().ledger.pause()
    if not res.ok:
        raise HTTPException(status_code=500, detail=res.reason or "Gagal pause ledger")
    return {"paused": True, "gas": res.gas, "tx_hash": res.tx_hash}


@router.post("/unpause", dependencies=[Depends(require_admin)])
def unpause_ledger():
    """Aktifkan kembali pencatatan ledger setelah insiden selesai ditangani."""
    res = get_coordinator().ledger.unpause()
    if not res.ok:
        raise HTTPException(status_code=500, detail=res.reason or "Gagal unpause ledger")
    return {"paused": False, "gas": res.gas, "tx_hash": res.tx_hash}


@router.post("/revoke/{client_id}", dependencies=[Depends(require_admin)])
def revoke_client(client_id: str):
    """Cabut hak partisipasi klien Byzantine (client_id hex 64 karakter)."""
    try:
        cid_bytes = bytes.fromhex(client_id)
        if len(cid_bytes) != 32:
            raise ValueError("panjang harus 32 byte")
    except ValueError as e:
        raise HTTPException(status_code=400, detail="client_id harus hex 64 karakter (32 byte)") from e
    res = get_coordinator().ledger.revoke_client(cid_bytes)
    if not res.ok:
        raise HTTPException(status_code=500, detail=res.reason or "Gagal mencabut klien")
    return {"revoked": True, "client_id": client_id, "gas": res.gas, "tx_hash": res.tx_hash}


@router.get("/{round_id}")
def get_audit(round_id: int):
    """Jejak audit satu ronde langsung dari ledger (simulated hash-chain atau kontrak AuditTrail)."""
    out = get_coordinator().audit(round_id)
    if not out["updates"] and out["global_model"] is None:
        raise HTTPException(status_code=404, detail="Ronde belum memiliki jejak audit")
    return out

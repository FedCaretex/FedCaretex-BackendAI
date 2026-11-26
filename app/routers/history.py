from fastapi import APIRouter, Depends, HTTPException

from app.config import load_settings
from app.schemas import HistoryItem
from app.security import current_user
from app.store import store

router = APIRouter(tags=["history"])


@router.get("/history/{user_id}", response_model=list[HistoryItem])
def get_history(user_id: str, user: dict | None = Depends(current_user)):
    if load_settings().is_prod:  # prod: hanya riwayat milik sendiri
        if user is None:
            raise HTTPException(status_code=401, detail="Token diperlukan")
        if user["user_id"] != user_id:
            raise HTTPException(status_code=403, detail="Bukan riwayat milik Anda")
    return [HistoryItem(**item) for item in store.get_history(user_id)]

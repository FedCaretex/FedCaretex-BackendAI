from fastapi import APIRouter, Depends, Header, HTTPException

from app.schemas import AuthResponse, LoginRequest, OAuthLoginRequest, RegisterRequest
from app.security import _bearer, rate_limit, require_user
from app.store import store

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post("/register", response_model=AuthResponse, dependencies=[Depends(rate_limit("auth"))])
def register(body: RegisterRequest):
    try:
        user = store.register(body.name, body.email, body.password)
        session = store.login(body.email, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AuthResponse(
        access_token=session["access_token"],
        user_id=user["user_id"],
        name=user["name"],
        email=user["email"],
    )

@router.post("/login", response_model=AuthResponse, dependencies=[Depends(rate_limit("auth"))])
def login(body: LoginRequest):
    try:
        session = store.login(body.email, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    return AuthResponse(
        access_token=session["access_token"],
        user_id=session["user_id"],
        name=session["name"],
        email=session["email"],
    )

@router.post("/oauth", response_model=AuthResponse, dependencies=[Depends(rate_limit("auth"))])
def oauth_login(body: OAuthLoginRequest):
    """Autentikasi 1-klik melalui Google Sign-In atau Sign in with Apple."""
    session = store.oauth_login(
        email=body.email,
        name=body.name,
        photo_url=body.photo_url,
    )
    return AuthResponse(
        access_token=session["access_token"],
        user_id=session["user_id"],
        name=session["name"],
        email=session["email"],
        photo_url=session.get("photo_url"),
    )

@router.get("/me")
def me(user: dict = Depends(require_user)):
    """Profil pemilik token (untuk memeriksa sesi di aplikasi)."""
    return user

@router.post("/logout")
def logout(authorization: str | None = Header(default=None), _: dict = Depends(require_user)):
    """Cabut token yang sedang dipakai."""
    token = _bearer(authorization)
    return {"revoked": bool(token and store.revoke_token(token))}
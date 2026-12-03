"""Keamanan gateway: hash kata sandi, token, mode prod, rate limit, agregasi robust via HTTP."""

import base64
import os
import time

import numpy as np
import pytest

os.environ.update(
    {"FL_BOOTSTRAP_ROUNDS": "2", "FL_MIN_CLIENTS": "2", "LEDGER": "simulated", "DP_ENABLED": "1"}
)

from fastapi.testclient import TestClient  # noqa: E402

from app.config import load_settings, validate_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.passwords import hash_password, verify_password  # noqa: E402
from app.security import reset_rate_limits  # noqa: E402
from app.services.fl_service import reset_coordinator  # noqa: E402
from app.store import SqliteStore, UserModel, store  # noqa: E402
from flsys.client import decode_global  # noqa: E402
from flsys.identity import ClientIdentity  # noqa: E402
from flsys.serialize import sha256_hex, to_canonical_bytes  # noqa: E402

PATIENT = {
    "gender": "Female", "age": 50, "hypertension": 0, "heart_disease": 0,
    "smoking_history": "never", "bmi": 28.0, "HbA1c_level": 6.5, "blood_glucose_level": 150,
}  # fmt: skip
ADMIN = "x" * 24


@pytest.fixture()
def client():
    reset_rate_limits()
    reset_coordinator()
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def prod(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN)


def _signup(c, email):
    r = c.post("/auth/register", json={"name": "Uji", "email": email, "password": "rahasia123"})
    assert r.status_code == 200, r.text
    j = r.json()
    return j["user_id"], {"Authorization": f"Bearer {j['access_token']}"}


# ------------------------------------------------------------------ kata sandi
def test_password_hash_roundtrip_and_salt():
    a, b = hash_password("kata-sandi"), hash_password("kata-sandi")
    assert a != b and a.startswith("pbkdf2_sha256$")
    assert verify_password("kata-sandi", a) == (True, False)
    assert verify_password("salah", a)[0] is False
    assert verify_password("x", "pbkdf2_sha256$bukan$format")[0] is False


def test_legacy_plaintext_password_is_upgraded_on_login(tmp_path):
    st = SqliteStore(f"sqlite:///{tmp_path}/legacy.db", seed_demo=False)
    with st.SessionLocal() as db:
        db.add(UserModel(user_id="u1", name="Lama", email="lama@x.id", password="polos123"))
        db.commit()
    assert st.login("lama@x.id", "polos123")["user_id"] == "u1"
    with st.SessionLocal() as db:
        assert db.query(UserModel).one().password.startswith("pbkdf2_sha256$")
    with pytest.raises(ValueError):
        st.login("lama@x.id", "salah")


def test_register_login_never_return_password_hash(client):
    _, h = _signup(client, "a@x.id")
    assert "password" not in client.get("/auth/me", headers=h).json()


# ----------------------------------------------------------------------- token
def test_token_expires_and_logout_revokes(client):
    uid, h = _signup(client, "b@x.id")
    assert client.get("/auth/me", headers=h).json()["user_id"] == uid
    assert client.post("/auth/logout", headers=h).json() == {"revoked": True}
    assert client.get("/auth/me", headers=h).status_code == 401

    tok = store.login("b@x.id", "rahasia123")["access_token"]
    time.sleep(0.02)
    assert store.user_for_token(tok, ttl_hours=1e-6) is None  # kedaluwarsa -> dihapus
    assert store.user_for_token(tok, ttl_hours=1) is None


def test_invalid_authorization_header_is_ignored_in_dev(client):
    r = client.post("/predict", json=PATIENT, headers={"Authorization": "Bearer palsu"})
    assert r.status_code == 200  # dev: tetap anonim (demo-user)


# ------------------------------------------------------------------- mode prod
def test_prod_requires_token_for_predict_and_scopes_history(prod, client):
    assert client.post("/predict", json=PATIENT).status_code == 401
    uid, h = _signup(client, "c@x.id")
    other, h2 = _signup(client, "d@x.id")
    # user_id di body diabaikan: riwayat tercatat atas pemilik token
    assert client.post("/predict", json={**PATIENT, "user_id": other}, headers=h).status_code == 200
    assert len(client.get(f"/history/{uid}", headers=h).json()) == 1
    assert client.get(f"/history/{uid}", headers=h2).status_code == 403
    assert client.get(f"/history/{uid}").status_code == 401
    assert client.get(f"/history/{other}", headers=h2).json() == []


def test_prod_admin_endpoints_need_admin_token(prod, client):
    for path, method in (("/fl/aggregate", "post"), ("/fl/history", "get"), ("/fl/anomalies", "get")):
        call = getattr(client, method)
        assert call(path).status_code == 401
        assert call(path, headers={"X-Admin-Token": "salah-salah-salah-salah"}).status_code == 403
        assert call(path, headers={"X-Admin-Token": ADMIN}).status_code in (200, 409)


def test_prod_disables_demo_dataset_and_hides_config_secrets(prod, client):
    assert client.get("/dataset/random").status_code == 404
    cfg = client.get("/fl/status").json()["config"]
    assert "admin_token" not in cfg and "database_url" not in cfg and "ledger_rpc_url" not in cfg


def test_dev_with_admin_token_enforces_it(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN)
    assert client.post("/fl/aggregate").status_code == 401
    assert client.post("/fl/aggregate", headers={"X-Admin-Token": ADMIN}).status_code == 409


def test_validate_settings_rejects_unsafe_prod(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    with pytest.raises(ValueError):
        validate_settings(load_settings())
    monkeypatch.setenv("ADMIN_TOKEN", "pendek")
    with pytest.raises(ValueError):
        validate_settings(load_settings())
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN)
    validate_settings(load_settings())
    monkeypatch.setenv("AGGREGATOR", "rata-rata")
    with pytest.raises(ValueError):
        validate_settings(load_settings())


# ------------------------------------------------------------------ rate limit
def test_rate_limit_on_login_and_register_client(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "3")
    reset_rate_limits()
    bad = {"email": "tidak@ada.id", "password": "salah-salah"}
    assert [client.post("/auth/login", json=bad).status_code for _ in range(3)] == [401] * 3
    r = client.post("/auth/login", json=bad)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    pk = ClientIdentity(seed=b"rl").public_key.hex()
    codes = [client.post("/fl/register-client", json={"public_key": pk}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


# ------------------------------------------------------- ambang risiko via HTTP
def test_thresholds_endpoint_and_category_consistency(client):
    t = client.get("/fl/thresholds").json()
    assert t["source"] == "validation" and t["low"] <= t["high"] and t["at_recall"]["recall"] >= 0.9
    g = client.get("/fl/global-model").json()
    assert g["risk_thresholds"]["low"] == t["low"] and g["risk_thresholds"]["high"] == t["high"]
    j = client.post("/predict", json=PATIENT).json()
    p = j["probability"]
    expect = "Rendah" if p < t["low"] else ("Sedang" if p < t["high"] else "Tinggi")
    assert j["category"] == expect


def test_thresholds_fall_back_to_config_when_disabled(monkeypatch):
    monkeypatch.setenv("CALIBRATE_THRESHOLDS", "0")
    monkeypatch.setenv("RISK_LOW", "0.2")
    monkeypatch.setenv("RISK_HIGH", "0.7")
    reset_coordinator()
    with TestClient(app) as c:
        t = c.get("/fl/thresholds").json()
        assert t["source"] == "config" and (t["low"], t["high"]) == (0.2, 0.7)
    monkeypatch.delenv("CALIBRATE_THRESHOLDS")
    reset_coordinator()


# ------------------------------------------------ agregasi robust lewat gateway
def _raw_update(g, ident, delta, n):
    payload = to_canonical_bytes(np.asarray(delta, dtype=np.float32))
    h = sha256_hex(payload)
    return {
        "client_id": ident.client_id.hex(), "round_id": g["round_id"], "num_examples": n,
        "payload_b64": base64.b64encode(payload).decode(), "hash": h,
        "signature": ident.sign(g["round_id"], h).hex(),
    }  # fmt: skip


def _round(c, deltas, ns):
    ids = [ClientIdentity(seed=f"rb-{i}".encode()) for i in range(len(deltas))]
    for i in ids:
        assert c.post("/fl/register-client", json={"public_key": i.public_key.hex()}).status_code == 200
    g = c.get("/fl/global-model").json()
    before = decode_global(g)
    for ident, d, n in zip(ids, deltas, ns):
        r = c.post("/fl/submit-update", json=_raw_update(g, ident, d, n))
        assert r.status_code == 200, r.text
    after = decode_global(c.get("/fl/global-model").json())
    return after - before


def test_median_aggregator_blocks_poisoned_update(monkeypatch):
    monkeypatch.setenv("FL_MIN_CLIENTS", "3")
    monkeypatch.setenv("AGGREGATOR", "median")
    reset_coordinator()
    P = 1057
    with TestClient(app) as c:
        change = _round(c, [np.full(P, 0.01), np.full(P, 0.02), np.full(P, 1000.0)], [100] * 3)
    assert np.abs(change).max() < 0.05  # FedAvg akan bergeser ~333
    monkeypatch.setenv("FL_MIN_CLIENTS", "2")
    monkeypatch.delenv("AGGREGATOR")
    reset_coordinator()


def test_max_examples_cap_limits_inflated_weight(monkeypatch):
    monkeypatch.setenv("AGGREGATOR", "fedavg")
    P = 1057
    d = [np.full(P, 1.0), np.full(P, -1.0)]
    reset_coordinator()
    with TestClient(app) as c:
        raw = _round(c, d, [100, 10**9])
    assert np.allclose(raw, -1.0, atol=0.01)  # tanpa batas: klien curang mendominasi
    monkeypatch.setenv("MAX_EXAMPLES_PER_CLIENT", "100")
    reset_coordinator()
    with TestClient(app) as c:
        capped = _round(c, d, [100, 10**9])
    assert np.abs(capped).max() < 0.01  # bobot setara -> saling meniadakan
    monkeypatch.delenv("MAX_EXAMPLES_PER_CLIENT")
    reset_coordinator()

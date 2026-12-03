"""Unit & integration tests for FedCaretex v2 opt-in extensions:
1. What-If Simulator (POST /predict/what-if)
2. FLAME Byzantine-robust aggregation & ALIE stealth attack
3. AuditTrailV2 (Pausable circuit breaker, client revocation, O(1) batch commit,
   on-chain verifyChain, and lazy gas cache)
"""

from __future__ import annotations

import hashlib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from flsys.aggregation import aggregate_deltas, alie_attack, flame_aggregate
from flsys.ledger import EvmLedger, SimulatedLedger


def _h(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _cid(label: str) -> bytes:
    return hashlib.sha256(label.encode()).digest()


# ---------------------------------------------------------------- 1. What-If Simulator
def test_what_if_endpoint_returns_delta_and_shap():
    client = TestClient(app)
    baseline = {
        "gender": "Male",
        "age": 55,
        "hypertension": 1,
        "heart_disease": 0,
        "smoking_history": "former",
        "bmi": 34.0,
        "HbA1c_level": 7.2,
        "blood_glucose_level": 200,
    }
    resp = client.post(
        "/predict/what-if",
        json={
            "baseline": baseline,
            "changes": {"bmi": 23.0, "blood_glucose_level": 100},
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert set(data["changed_features"].keys()) == {"bmi", "blood_glucose_level"}
    assert data["changed_features"]["bmi"] == {"before": 34.0, "after": 23.0}
    expected_delta = round(data["scenario_probability"] - data["baseline_probability"], 6)
    assert data["delta_probability"] == pytest.approx(expected_delta, abs=1e-6)
    assert len(data["shap_deltas"]) == 8
    assert "shap_breakdown" in data["scenario"]
    assert data["scenario"]["category"] in ("Rendah", "Sedang", "Tinggi")


# ---------------------------------------------------------------- 2. FLAME & ALIE
def test_flame_flags_byzantine_outliers_and_preserves_benign():
    rng = np.random.default_rng(42)
    base_dir = np.ones(20, dtype=np.float32)
    benign = [base_dir + rng.normal(0, 0.05, size=20).astype(np.float32) for _ in range(5)]
    malicious = [(-15.0 * base_dir).astype(np.float32), (-12.0 * base_dir).astype(np.float32)]
    all_deltas = benign + malicious

    agg, flagged = flame_aggregate(all_deltas)
    assert agg.shape == (20,)
    assert np.all(np.isfinite(agg))
    # Both malicious clients (indices 5, 6) should be flagged
    assert 5 in flagged and 6 in flagged
    # Aggregated direction must remain strongly aligned with benign clients
    cos_sim = float(np.dot(agg, base_dir) / (np.linalg.norm(agg) * np.linalg.norm(base_dir)))
    assert cos_sim > 0.95

    # Also verify aggregate_deltas(..., method="flame") routes properly
    agg2 = aggregate_deltas(all_deltas, [10.0] * len(all_deltas), method="flame")
    np.testing.assert_allclose(agg2, agg, atol=1e-6)


def test_alie_attack_generates_stealth_perturbation():
    rng = np.random.default_rng(7)
    benign = [rng.normal(1.0, 0.2, size=16).astype(np.float32) for _ in range(6)]
    adv = alie_attack(benign, n_total=8, n_malicious=2)
    assert adv.shape == (16,)
    assert np.all(np.isfinite(adv))
    mu = np.mean(benign, axis=0)
    # ALIE shifts every coordinate below benign mean by z_max * std
    assert np.all(adv < mu)


# ---------------------------------------------------------------- 3. AuditTrailV2
@pytest.mark.parametrize("ledger_cls", [SimulatedLedger, EvmLedger])
def test_ledger_pause_revoke_and_batch_chain(ledger_cls):
    ledger = ledger_cls()
    c_good = _cid("client-good")
    c_bad = _cid("client-bad")

    # 1. Circuit breaker pause / unpause
    assert ledger.pause().ok
    assert not ledger.submit_model_update(1, c_good, 1, _h("u1")).ok
    assert not ledger.submit_round_batch(1, 1, _h("root1"), _h("g1"), 3).ok
    assert ledger.unpause().ok

    # 2. Client revocation
    assert ledger.revoke_client(c_bad).ok
    assert not ledger.submit_model_update(1, c_bad, 1, _h("bad")).ok
    assert ledger.submit_model_update(1, c_good, 1, _h("good")).ok

    # 3. O(1) batch commit + on-chain verifyChain
    r1 = ledger.submit_round_batch(1, 1, _h("root-r1"), _h("global-r1"), 5)
    r2 = ledger.submit_round_batch(2, 2, _h("root-r2"), _h("global-r2"), 5)
    assert r1.ok and r2.ok
    assert ledger.verify_global(1, _h("global-r1"))
    assert ledger.verify_global(2, _h("global-r2"))
    assert ledger.verify_chain()


def test_evm_batch_saves_gas_and_lazy_cache_works():
    # Per-client baseline: 5 client updates + 1 global = 6 tx
    base_ledger = EvmLedger(optimized=False)
    gas_per_client = 0
    for i in range(5):
        res = base_ledger.submit_model_update(1, _cid(f"c{i}"), 1, _h(f"u{i}"))
        assert res.ok and res.gas
        gas_per_client += res.gas
    g_res = base_ledger.submit_global_model(1, 1, _h("g1"))
    assert g_res.ok and g_res.gas
    gas_per_client += g_res.gas

    # Batched + lazy gas cache: 1 tx per round
    opt_ledger = EvmLedger(optimized=True)
    b1 = opt_ledger.submit_round_batch(1, 1, _h("root1"), _h("g1"), 5)
    b2 = opt_ledger.submit_round_batch(2, 2, _h("root2"), _h("g2"), 5)
    assert b1.ok and b2.ok and b1.gas and b2.gas
    assert "submitRoundBatch" in opt_ledger._gas_cache
    assert opt_ledger.get_chain_length() == 2
    assert opt_ledger.verify_chain()
    # Batch O(1) must use significantly less gas than 6 separate transactions
    assert b1.gas < gas_per_client * 0.5


def test_audit_circuit_breaker_http_endpoints():
    client = TestClient(app)

    r0 = client.get("/audit/verify-chain")
    assert r0.status_code == 200, r0.text
    assert r0.json()["valid"] is True
    assert r0.json()["paused"] is False

    assert client.post("/audit/pause").json()["paused"] is True
    assert client.get("/audit/verify-chain").json()["paused"] is True
    assert client.post("/audit/unpause").json()["paused"] is False

    bad_hex = _h("malicious-client-http")
    r_rev = client.post(f"/audit/revoke/{bad_hex}")
    assert r_rev.status_code == 200, r_rev.text
    assert r_rev.json()["revoked"] is True

    # Invalid client_id format must return 400
    assert client.post("/audit/revoke/not-valid-hex").status_code == 400


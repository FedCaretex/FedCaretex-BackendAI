# FedCaretex-BackendAI

Privacy-preserving **Federated Learning Gateway**, **Explainable Diabetes Risk AI (MLP + Exact SHAP)**, **Unified Open Wearables API**, and **Blockchain Audit Trail** backend built with FastAPI, NumPy, SQLAlchemy, and Web3.

## Core Capabilities
- **Clinical Risk Inference & Exact XAI (`POST /predict`, `POST /predict/what-if`)**
  - Evaluates the 8 official clinical features (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`) encoded into 15 standardized inputs.
  - Computes **Exact Shapley Values** across all $2^8 = 256$ feature coalitions with verified efficiency ($\sum \phi_i = f(x) - f(\text{baseline})$).
  - Supports interactive counterfactual *What-If* simulations and calibrated 3-tier risk thresholds (`Rendah`, `Sedang`, `Tinggi`).
- **Federated Learning & Byzantine Defense (`/fl/*`)**
  - Supports `FedAvg`, `FedProx`, `Trimmed Mean`, `Krum`, and `FLAME` aggregation alongside ALIE/Byzantine attack evaluation.
  - Verifies Ed25519 client signatures and canonical `FLM1` SHA-256 weight hashes identical to the Dart mobile engine.
- **Blockchain Audit Trail (`/audit/*`, `chain/contracts/AuditTrail.sol`)**
  - Supports simulated hash-chain and EVM networks (Anvil / Optimism L2) with `submitRoundBatch` ($O(1)$), `verifyChain`, `pause`/`unpause`, and `revokeClient`.
- **Unified Open Wearables & Auth (`/auth/*`, `/api/v1/*`)**
  - Email/password authentication + Google/Apple OAuth (`POST /auth/oauth`) backed by SQLite or PostgreSQL (Neon / Supabase).
  - Unified biometric summary endpoints (`GET/POST /api/v1/users/{user_id}/summaries/daily`).

## Benchmark Summary (`diabetes_prediction_dataset.csv`, 100k records)
| Scenario | Accuracy | Recall | ROC-AUC |
|---|---:|---:|---:|
| E1 Centralized | 90.29% | 90.07% | **0.9755** |
| E3 FedAvg (Non-IID) | 92.76% | 75.56% | **0.9621** |
| E5 FedProx + DP ($\sigma = 0.5$) | 91.47% | 71.35% | **0.9578** |
| E6 Integrated ($\sigma = 1.0$) | 89.68% | 50.20% | **0.9363** |

## Local Development
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Testing
```bash
python -m pytest -q
```
All **84 automated tests** cover model parity, Exact SHAP, DP clipping, Byzantine aggregation, Ed25519 security, EVM ledger, and REST endpoints.

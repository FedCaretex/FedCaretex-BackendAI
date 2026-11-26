"""Evaluasi validasi eksternal model FedCaretex pada CDC NHANES 2021-2023 (8/8 fitur lengkap).

Penggunaan:
    python scripts/nhanes_external_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flsys import model as M
from flsys.data import (
    load_dataset,
    partition_dirichlet,
    partition_iid,
    preprocess,
    stratified_split,
)
from flsys.fedlearn import FLConfig, run_centralized, run_federated
from flsys.metrics import classification_metrics

NHANES_DIR = ROOT / "data" / "nhanes_2021_2023"
NHANES_CSV = NHANES_DIR / "nhanes_2021_2023_diabetes.csv"
PRIMARY_CSV = ROOT / "data" / "diabetes_prediction_dataset.csv"


def build_nhanes_csv() -> pd.DataFrame:
    """Gabungkan 8 file .xpt CDC NHANES 2021-2023 (Cycle L) menjadi CSV 8 fitur klinis."""
    if NHANES_CSV.exists():
        return pd.read_csv(NHANES_CSV)

    demo = pd.read_sas(NHANES_DIR / "DEMO_L.xpt")[["SEQN", "RIAGENDR", "RIDAGEYR"]]
    bmx = pd.read_sas(NHANES_DIR / "BMX_L.xpt")[["SEQN", "BMXBMI"]]
    ghb = pd.read_sas(NHANES_DIR / "GHB_L.xpt")[["SEQN", "LBXGH"]]
    glu = pd.read_sas(NHANES_DIR / "GLU_L.xpt")[["SEQN", "LBXGLU"]]
    bpq = pd.read_sas(NHANES_DIR / "BPQ_L.xpt")[["SEQN", "BPQ020"]]
    mcq = pd.read_sas(NHANES_DIR / "MCQ_L.xpt")[
        ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]
    ]
    smq = pd.read_sas(NHANES_DIR / "SMQ_L.xpt")[["SEQN", "SMQ020", "SMQ040"]]
    diq = pd.read_sas(NHANES_DIR / "DIQ_L.xpt")[["SEQN", "DIQ010"]]

    df = demo.merge(bmx, on="SEQN").merge(ghb, on="SEQN").merge(glu, on="SEQN")
    for tbl in (bpq, mcq, smq, diq):
        df = df.merge(tbl, on="SEQN", how="left")

    df = df[df["RIDAGEYR"] >= 18].copy()
    df = df.dropna(subset=["RIAGENDR", "RIDAGEYR", "BMXBMI", "LBXGH", "LBXGLU", "DIQ010"])
    df = df[df["DIQ010"].isin([1.0, 2.0])].copy()

    out = pd.DataFrame()
    out["gender"] = df["RIAGENDR"].map({1.0: "Male", 2.0: "Female"})
    out["age"] = df["RIDAGEYR"].astype(float)
    out["hypertension"] = (df["BPQ020"] == 1.0).astype(int)
    out["heart_disease"] = (
        (df["MCQ160B"] == 1.0)
        | (df["MCQ160C"] == 1.0)
        | (df["MCQ160D"] == 1.0)
        | (df["MCQ160E"] == 1.0)
    ).astype(int)

    def _map_smoke(row):
        if row["SMQ020"] == 2.0:
            return "never"
        if row["SMQ020"] == 1.0:
            if row["SMQ040"] in (1.0, 2.0):
                return "current"
            if row["SMQ040"] == 3.0:
                return "former"
            return "ever"
        return "No Info"

    out["smoking_history"] = df.apply(_map_smoke, axis=1)
    out["bmi"] = df["BMXBMI"].astype(float)
    out["HbA1c_level"] = df["LBXGH"].astype(float)
    out["blood_glucose_level"] = df["LBXGLU"].astype(float)
    out["diabetes_diag_only"] = (df["DIQ010"] == 1.0).astype(int)
    out["diabetes"] = (
        (df["DIQ010"] == 1.0) | (df["LBXGH"] >= 6.5) | (df["LBXGLU"] >= 126.0)
    ).astype(int)

    out.to_csv(NHANES_CSV, index=False)
    return out


def main():
    out = build_nhanes_csv()
    X_tr_all, y_tr_all, _ = load_dataset(str(PRIMARY_CSV))
    X_nh = preprocess(out)
    y_ada = out["diabetes"].to_numpy(dtype=np.float32)
    y_doc = out["diabetes_diag_only"].to_numpy(dtype=np.float32)

    scenarios = ["E1", "E2", "E4", "E5_sigma0.5", "E6_sigma1.0"]
    res_ada = {k: [] for k in scenarios}
    res_doc = {k: [] for k in scenarios}

    for s in (0, 1, 2):
        sp = stratified_split(X_tr_all, y_tr_all, seed=s)
        iid = [(sp.X_train[p], sp.y_train[p]) for p in partition_iid(len(sp.y_train), 10, s)]
        non = [
            (sp.X_train[p], sp.y_train[p])
            for p in partition_dirichlet(sp.y_train, 10, 0.5, s)
        ]
        ev = (sp.X_val, sp.y_val, sp.X_test, sp.y_test)
        cfg_base = dict(rounds=30, local_epochs=2, lr=0.05, batch_size=64, seed=s)

        models = {
            "E1": run_centralized(
                sp.X_train, sp.y_train, *ev[:2], *ev[2:], epochs=60, lr=0.05, batch_size=64, seed=s
            )["params"],
            "E2": run_federated(FLConfig(algo="fedavg", **cfg_base), iid, *ev)["params"],
            "E4": run_federated(FLConfig(algo="fedprox", prox_mu=0.1, **cfg_base), non, *ev)[
                "params"
            ],
            "E5_sigma0.5": run_federated(
                FLConfig(
                    algo="fedprox",
                    prox_mu=0.1,
                    use_dp=True,
                    clip_norm=0.25,
                    noise_multiplier=0.5,
                    **cfg_base,
                ),
                non,
                *ev,
            )["params"],
            "E6_sigma1.0": run_federated(
                FLConfig(
                    algo="fedprox",
                    prox_mu=0.1,
                    use_dp=True,
                    clip_norm=0.1,
                    noise_multiplier=1.0,
                    **cfg_base,
                ),
                non,
                *ev,
            )["params"],
        }
        for k, w in models.items():
            res_ada[k].append(classification_metrics(y_ada, M.predict_proba(w, X_nh)))
            res_doc[k].append(classification_metrics(y_doc, M.predict_proba(w, X_nh)))

    summary = {"n_rows": len(out), "ada_label": {}, "doctor_diag_label": {}}
    for label_key, bucket in (("ada_label", res_ada), ("doctor_diag_label", res_doc)):
        print(f"\n=== NHANES 2021-2023 ({label_key}) ===")
        for k, vals in bucket.items():
            aucs = [v["auc"] for v in vals]
            recs = [v["recall"] for v in vals]
            summary[label_key][k] = {
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)),
                "recall_0.5_mean": float(np.mean(recs)),
            }
            print(
                f"  {k:12s}: AUC={np.mean(aucs):.4f} +- {np.std(aucs, ddof=1):.4f} "
                f"| Recall@0.5={np.mean(recs):.4f}"
            )

    out_json = ROOT / "results_dp_tuned" / "nhanes_external_eval.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nRingkasan disimpan ke: {out_json}")


if __name__ == "__main__":
    main()

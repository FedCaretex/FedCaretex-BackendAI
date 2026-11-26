"""Uji eksternal Pima (Metode 2.2, naskah Tabel 9): model dilatih pada Diabetes Prediction Dataset,
diuji pada Pima dengan irisan atribut glukosa, BMI, usia. Lima fitur lain diisi nilai netral.

Pakai:  python scripts/pima_external_eval.py [seed ...]
Keluaran: results_dp_tuned/pima_external_seed{seed}.json  (Pima diunduh otomatis bila belum ada)
"""
import json

import numpy as np
import pandas as pd

from _common import DATA_CSV, RESULTS, QUICK, chosen, ensure_pima, rounds, seeds_from_argv
from flsys import data as D
from flsys import model as M
from flsys.fedlearn import FLConfig, run_centralized, run_federated
from flsys.metrics import auc_roc


def pr(yt, p, t):
    yh = p >= t
    tp = int((yh & (yt == 1)).sum()); fp = int((yh & (yt == 0)).sum())
    fn = int((~yh & (yt == 1)).sum()); tn = int((~yh & (yt == 0)).sum())
    return dict(prec=tp / max(tp + fp, 1), rec=tp / max(tp + fn, 1), fn=fn, tp=tp, fp=fp, tn=tn,
                acc=(tp + tn) / len(yt))


def rec90_thr(pv, yv):
    ts = np.linspace(0.005, 0.995, 199)
    ok = [t for t in ts if pr(yv, pv, t)["rec"] >= 0.9]
    return float(max(ok)) if ok else 0.005


def run_seed(seed: int) -> dict:
    ch = chosen(seed); mu = ch["mu"]
    raw = pd.read_csv(DATA_CSV)
    X, y, _ = D.load_dataset(DATA_CSV)
    sp = D.stratified_split(X, y, seed)
    iid = D.partition_iid(len(sp.y_train), 10, seed)
    non = D.partition_dirichlet(sp.y_train, 10, 0.5, seed)
    mk = lambda parts: [(sp.X_train[p], sp.y_train[p]) for p in parts]
    ev = (sp.X_val, sp.y_val, sp.X_test, sp.y_test)
    R = rounds()
    base = dict(rounds=R, local_epochs=2, lr=0.05, batch_size=64, seed=seed)

    pm = pd.read_csv(ensure_pima(), header=None,
                     names=["preg", "glucose", "bp", "skin", "insulin", "bmi", "dpf", "age", "outcome"])
    n_all = len(pm)
    pm = pm[(pm.glucose > 0) & (pm.bmi > 0)].reset_index(drop=True)
    df = pd.DataFrame({
        "gender": "Female", "age": pm.age.astype(float), "hypertension": 0, "heart_disease": 0,
        "smoking_history": raw.smoking_history.mode()[0], "bmi": pm.bmi,
        "HbA1c_level": float(raw.HbA1c_level.median()), "blood_glucose_level": pm.glucose.astype(float),
    })
    Xp, yp = D.preprocess(df), pm.outcome.to_numpy()
    out = dict(seed=seed, n_all=n_all, n_used=len(pm), prev=float(yp.mean()),
               glucose_only_auc=auc_roc(yp, pm.glucose.to_numpy(float)), res={})

    def ev_params(name, params):
        pv = M.predict_proba(params, sp.X_val); pp = M.predict_proba(params, Xp)
        pt = M.predict_proba(params, sp.X_test)
        t90 = rec90_thr(pv, sp.y_val)
        out["res"][name] = dict(int_auc=auc_roc(sp.y_test, pt), pima_auc=auc_roc(yp, pp), thr90=t90,
                                at05=pr(yp, pp, 0.5), at_thr90=pr(yp, pp, t90), mean_p=float(pp.mean()))
        print(f"seed {seed} {name}: internal AUC {out['res'][name]['int_auc']:.3f} | "
              f"Pima AUC {out['res'][name]['pima_auc']:.3f}", flush=True)

    ev_params("E1", run_centralized(sp.X_train, sp.y_train, *ev[:2], *ev[2:], epochs=R * 2, lr=0.05,
                                    batch_size=64, seed=seed)["params"])
    ev_params("E2", run_federated(FLConfig(algo="fedavg", **base), mk(iid), *ev)["params"])
    ev_params("E3", run_federated(FLConfig(algo="fedavg", **base), mk(non), *ev)["params"])
    ev_params("E4", run_federated(FLConfig(algo="fedprox", prox_mu=mu, **base), mk(non), *ev)["params"])
    for sg in (("1.0",) if QUICK else ("0.5", "1.0", "2.0")):
        cfg = FLConfig(algo="fedprox", prox_mu=mu, use_dp=True, clip_norm=ch["clip"][sg],
                       noise_multiplier=float(sg), **base)
        ev_params("E5_" + sg, run_federated(cfg, mk(non), *ev)["params"])
    return out


if __name__ == "__main__":
    for s in seeds_from_argv():
        (RESULTS / f"pima_external_seed{s}.json").write_text(json.dumps(run_seed(s), indent=1), encoding="utf8")

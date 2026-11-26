"""E5 diperluas: grid sigma lebih rapat + kalibrasi ambang di VALIDASI (naskah Tabel 6).

Pakai:  python scripts/e5_extended_sweep.py [seed ...]      (bawaan: 0 1 2)
Keluaran: results_dp_tuned/e5_extended_seed{seed}.json
"""
import json
import time

import numpy as np

from _common import DATA_CSV, RESULTS, QUICK, chosen, rounds, seeds_from_argv
from flsys import data as D
from flsys import model as M
from flsys.fedlearn import FLConfig, run_federated

SIGMAS = (0.5,) if QUICK else (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
CLIPS = (0.25,) if QUICK else (0.1, 0.25, 0.5)


def pr(y, p, t):
    yh = p >= t
    tp = int((yh & (y == 1)).sum()); fp = int((yh & (y == 0)).sum()); fn = int((~yh & (y == 1)).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def calib(pv, yv, pt, yt):
    ts = np.linspace(0.005, 0.995, 199)
    f1 = [(2 * p * r / (p + r) if p + r > 0 else 0) for p, r in (pr(yv, pv, t) for t in ts)]
    t_f1 = ts[int(np.argmax(f1))]
    ok = [t for t in ts if pr(yv, pv, t)[1] >= 0.90]
    t_r = max(ok) if ok else ts[0]
    out = {}
    for name, t in (("f1", t_f1), ("rec90", t_r)):
        p, r = pr(yt, pt, t)
        out[name] = {"thr": float(t), "test_prec": p, "test_rec": r}
    return out


def run_seed(seed: int) -> list:
    mu = chosen(seed)["mu"]
    X, y, _ = D.load_dataset(DATA_CSV)
    sp = D.stratified_split(X, y, seed)
    parts = D.partition_dirichlet(sp.y_train, 10, 0.5, seed)
    cd = [(sp.X_train[p], sp.y_train[p]) for p in parts]
    ev = (sp.X_val, sp.y_val, sp.X_test, sp.y_test)
    base = dict(rounds=rounds(), local_epochs=2, lr=0.05, batch_size=64, seed=seed)
    out, t0 = [], time.time()

    def record(tag, sg, C, o):
        pv = M.predict_proba(o["params"], sp.X_val); pt = M.predict_proba(o["params"], sp.X_test)
        out.append(dict(seed=seed, tag=tag, sigma=sg, C=C, eps=o.get("epsilon_rdp"),
                        val_auc=o["final_val"]["auc"], test_auc=o["final_test"]["auc"],
                        calib=calib(pv, sp.y_val, pt, sp.y_test)))
        print(f"[{round(time.time() - t0)}s] seed {seed} {tag} sigma={sg} C={C} "
              f"val={out[-1]['val_auc']:.3f} test={out[-1]['test_auc']:.3f}", flush=True)

    record("E4", None, None, run_federated(FLConfig(algo="fedprox", prox_mu=mu, **base), cd, *ev))
    for sg in SIGMAS:
        for C in CLIPS:
            cfg = FLConfig(algo="fedprox", prox_mu=mu, use_dp=True, clip_norm=C, noise_multiplier=sg, **base)
            record("E5", sg, C, run_federated(cfg, cd, *ev))
    return out


if __name__ == "__main__":
    for s in seeds_from_argv():
        rows = run_seed(s)
        (RESULTS / f"e5_extended_seed{s}.json").write_text(json.dumps(rows, indent=1), encoding="utf8")

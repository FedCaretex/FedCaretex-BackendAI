"""Periksa kebocoran akibat baris duplikat: AUC E4 pada seluruh set uji vs hanya baris uji yang
fiturnya TIDAK identik dengan baris latih (naskah Bagian 3.8).

Pakai:  python scripts/duplicate_leakage_check.py [seed ...]
Keluaran: results_dp_tuned/duplicate_check_seed{seed}.json
"""
import json

import numpy as np

from _common import DATA_CSV, RESULTS, chosen, rounds, seeds_from_argv
from flsys import data as D
from flsys import model as M
from flsys.fedlearn import FLConfig, run_federated
from flsys.metrics import auc_roc


def run_seed(seed: int) -> dict:
    X, y, _ = D.load_dataset(DATA_CSV)
    sp = D.stratified_split(X, y, seed)
    key = lambda A: [hash(r.tobytes()) for r in np.ascontiguousarray(A)]
    train_keys = set(key(sp.X_train))
    dup = np.array([k in train_keys for k in key(sp.X_test)])
    parts = D.partition_dirichlet(sp.y_train, 10, 0.5, seed)
    cd = [(sp.X_train[p], sp.y_train[p]) for p in parts]
    o = run_federated(FLConfig(algo="fedprox", prox_mu=chosen(seed)["mu"], rounds=rounds(), local_epochs=2,
                               lr=0.05, batch_size=64, seed=seed), cd, sp.X_val, sp.y_val, sp.X_test, sp.y_test)
    p = M.predict_proba(o["params"], sp.X_test)
    r = dict(seed=seed, n_test=len(dup), n_dup_in_train=int(dup.sum()), auc_all=auc_roc(sp.y_test, p),
             auc_nodup=auc_roc(sp.y_test[~dup], p[~dup]), pos_dup=int((sp.y_test[dup] == 1).sum()))
    print(r, flush=True)
    return r


if __name__ == "__main__":
    for s in seeds_from_argv():
        (RESULTS / f"duplicate_check_seed{s}.json").write_text(json.dumps(run_seed(s), indent=1), encoding="utf8")

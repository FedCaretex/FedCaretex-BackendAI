"""Ukur norma update klien SEBELUM clip pada pelatihan FedAvg tanpa DP, untuk memandu pilihan
clip norm C (naskah Bagian 3.4: median sekitar 1,4 pada ronde 1 dan sekitar 0,4 setelah ronde 5).

Pakai:  python scripts/norm_diagnostic.py [seed]        Keluaran: results_dp_tuned/norm_diagnostic.json
"""
import json

import numpy as np

from _common import DATA_CSV, RESULTS, rounds, seeds_from_argv
from flsys import data as D
from flsys import model as M

seed = seeds_from_argv()[0]
X, y, _ = D.load_dataset(DATA_CSV)
sp = D.stratified_split(X, y, seed)
parts = D.partition_dirichlet(sp.y_train, 10, 0.5, seed)
cd = [(sp.X_train[p], sp.y_train[p]) for p in parts]
w = M.init_params(seed).copy()
rows = []
for r in range(1, rounds() + 1):
    ds, ns = [], []
    for ci, (Xc, yc) in enumerate(cd):
        wl = M.train_local(w, Xc, yc, epochs=2, lr=0.05, batch_size=64, seed=seed * 100003 + r * 1009 + ci,
                           prox_mu=0.0, w_global=w)
        ds.append(wl - w); ns.append(len(yc))
    nr = [float(np.linalg.norm(d)) for d in ds]
    tot = sum(ns); agg = sum(d * (n / tot) for d, n in zip(ds, ns)); w = (w + agg).astype(np.float32)
    rows.append(dict(round=r, min=min(nr), median=float(np.median(nr)), max=max(nr),
                     agg_norm=float(np.linalg.norm(agg))))
    print(f"ronde {r:2d}: norma update min/median/maks = {rows[-1]['min']:.3f}/{rows[-1]['median']:.3f}/"
          f"{rows[-1]['max']:.3f}", flush=True)
(RESULTS / "norm_diagnostic.json").write_text(json.dumps(dict(seed=seed, rounds=rows), indent=1), encoding="utf8")

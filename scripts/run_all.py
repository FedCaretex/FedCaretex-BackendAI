"""Jalankan seluruh pipeline yang menghasilkan angka Hasil dan Pembahasan, lalu buat tabelnya.

Pakai (dari akar repo):
    python scripts/run_all.py                # lengkap, data asli (sekitar 30 menit pada 1 CPU)
    python scripts/run_all.py --quick        # uji asap cepat (data sintetis, hasil ke results_quick/)
    python scripts/run_all.py --skip-tests --only experiments,tables
Langkah: tests, experiments (E1-E6 + SHAP), extended (grid sigma), pima, duplicates, norms, tables.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["tests", "experiments", "extended", "pima", "duplicates", "norms", "tables"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="uji asap: data sintetis, 3 ronde, seed 0")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--only", default="", help="daftar langkah dipisah koma: " + ",".join(STEPS))
    a = ap.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"))
    if a.quick:
        env["QUICK"] = "1"
    res_dir = "results_quick" if a.quick else "results_dp_tuned"
    py = sys.executable
    plan = {
        "tests": [py, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        "experiments": [py, "run_experiments.py", "--out", res_dir] + (
            ["--seeds", "0", "--rounds", "3", "--clients", "5", "--shap-samples", "3", "--n-synth", "3000"]
            if a.quick else ["--csv", "data/diabetes_prediction_dataset.csv"]),
        "extended": [py, "scripts/e5_extended_sweep.py"],
        "pima": [py, "scripts/pima_external_eval.py"],
        "duplicates": [py, "scripts/duplicate_leakage_check.py"],
        "norms": [py, "scripts/norm_diagnostic.py"],
        "tables": [py, "scripts/make_tables.py"],
    }
    chosen = [s for s in a.only.split(",") if s] or STEPS
    if a.skip_tests and "tests" in chosen:
        chosen.remove("tests")
    if a.quick and "extended" in chosen:  # skrip diperluas/pima/duplikat butuh data asli
        for s in ("extended", "pima", "duplicates", "norms"):
            if s in chosen and not (ROOT / "data/diabetes_prediction_dataset.csv").exists():
                print(f"[lewati] {s}: data/diabetes_prediction_dataset.csv tidak ada")
                chosen.remove(s)
    for s in chosen:
        print(f"\n===== {s} =====", flush=True)
        t0 = time.time()
        rc = subprocess.call(plan[s], cwd=ROOT, env=env)
        print(f"----- {s}: {'selesai' if rc == 0 else 'GAGAL (kode %d)' % rc} dalam {time.time() - t0:.0f} dtk", flush=True)
        if rc != 0:
            return rc
    print(f"\nHasil ada di {res_dir}/ (tabel: {res_dir}/tables.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Bantuan bersama untuk skrip eksperimen: jalur, mode QUICK, dan parameter terpilih."""
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

QUICK = os.environ.get("QUICK") == "1"  # uji asap cepat: hasil ditulis ke results_quick/
RESULTS = ROOT / os.environ.get("RESULTS_DIR", "results_quick" if QUICK else "results_dp_tuned")
RESULTS.mkdir(exist_ok=True)

DATA_CSV = "data/diabetes_prediction_dataset.csv"
PIMA_CSV = "data/pima-indians-diabetes.data.csv"
PIMA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

# Cadangan bila summary.json belum ada (nilai dari run utama di naskah)
_MU = {0: 0.1, 1: 0.01, 2: 0.01}
_CLIP = {
    "0.5": {0: 0.25, 1: 0.25, 2: 0.25},
    "1.0": {0: 0.1, 1: 0.25, 2: 0.1},
    "2.0": {0: 0.1, 1: 0.1, 2: 0.1},
}


def seeds_from_argv() -> list[int]:
    given = [int(a) for a in sys.argv[1:] if a.lstrip("-").isdigit()]
    return given or ([0] if QUICK else [0, 1, 2])


def rounds() -> int:
    return 3 if QUICK else 30


def summary_path():
    for pattern in ("summary.json", "*_summary.json"):
        hits = sorted(glob.glob(str(RESULTS / pattern)))
        if hits:
            return Path(hits[0])
    return None


def chosen(seed: int) -> dict:
    """mu FedProx dan clip norm C terpilih (di validasi) untuk seed tertentu."""
    out = {"mu": _MU.get(seed, 0.01), "clip": {k: v.get(seed, 0.1) for k, v in _CLIP.items()}}
    p = summary_path()
    if p:
        runs = {r["seed"]: r for r in json.loads(p.read_text(encoding="utf8"))["runs"]}
        if seed in runs:
            r = runs[seed]
            out["mu"] = r.get("E4_mu", out["mu"])
            for sg, v in r.get("E5", {}).items():
                out["clip"][sg] = v["clip_chosen"]
    return out


def ensure_pima() -> str:
    if not (ROOT / PIMA_CSV).exists():
        import urllib.request

        print("Mengunduh Pima Indians Diabetes Dataset ...")
        urllib.request.urlretrieve(PIMA_URL, ROOT / PIMA_CSV)
    return PIMA_CSV

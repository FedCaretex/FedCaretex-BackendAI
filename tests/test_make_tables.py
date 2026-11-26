"""Tabel naskah harus dapat dibuat dari berkas hasil, berisi nilai yang masuk akal, dan konsisten."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables  # noqa: E402  (mengimpor _common, yang mengatur jalur dan folder hasil)


def _auc(text: str, row_start: str) -> float:
    line = next(l for l in text.splitlines() if l.startswith(row_start))
    m = re.findall(r"(\d,\d{4}) ± \d,\d{4}", line)
    return float(m[-1].replace(",", "."))


def test_format_helpers():
    assert make_tables.f(0.93628, 4) == "0,9363"
    assert make_tables.ms([0.9, 1.0], 2) == "0,95 ± 0,07"
    assert make_tables.ms([0.5], 2) == "0,50 ± 0,00"


def test_tables_present_and_consistent():
    text = make_tables.build()
    for k in range(3, 10):
        assert f"Tabel {k}." in text, f"Tabel {k} tidak ada"
    # urutan AUC: terpusat >= FedAvg IID, dan DP menurunkan AUC dibanding E4
    e1, e2, e4 = (_auc(text, f"| {n} ") for n in ("E1 Terpusat", "E2 FedAvg IID", "E4 FedProx Non-IID"))
    assert 0.90 < e4 < e1 <= 1.0 and e2 < e1
    s05, s20 = (_auc(text, f"| E5 σ = {s} ") for s in ("0,5", "2,0"))
    assert s20 < s05 < e4 + 0.01
    # E6 identik dengan E5 pada sigma yang sama (blockchain tidak mengubah model)
    e5_10 = next(l for l in text.splitlines() if l.startswith("| E5 σ = 1,0 |") and "C terpilih" not in l)
    e6 = next(l for l in text.splitlines() if l.startswith("| E6 terintegrasi"))
    assert e5_10.split("|")[-7:] == e6.split("|")[-7:]

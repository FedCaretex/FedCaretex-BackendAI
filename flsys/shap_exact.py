"""
===================================================================================
MODUL EXPLAINABLE AI: NILAI SHAPLEY EKSAK 256 KOALISI (flsys/shap_exact.py)
===================================================================================
Modul ini mengimplementasikan kalkulasi SHAP (SHapley Additive exPlanations) secara
EKSAK (tanpa sampling / aproksimasi stokastik) untuk 8 fitur klinis pasien.

KENAPA BISA EKSAK?
- Model hanya memiliki 8 fitur asli.
- Jumlah seluruh subset koalisi fitur yang mungkin adalah 2^8 = 256 kombinasi.
- 256 evaluasi model neural network dapat diproses secara batch dalam waktu ~6 ms,
  sehingga sangat cepat dan bahkan dapat dihitung langsung di smartphone (Dart).

PROPERTI MATEMATIS SHAPLEY:
1. Efisiensi (Efficiency Property):
     sum(phi_i untuk i=1..8) = f(x) - f(baseline)
   Jumlah total nilai atribusi fitur persis sama dengan selisih antara probabilitas
   prediksi pasien f(x) dan probabilitas dasar populasi f(baseline).

2. Pengelompokan One-Hot (Feature Grouping):
   Fitur kategorik seperti 'gender' (3 kolom) dan 'smoking_history' (6 kolom)
   dikelompokkan kembali sehingga kontribusinya dihitung sebagai 1 entitas fitur utuh.
===================================================================================
"""

from __future__ import annotations

from itertools import product
from math import factorial
import numpy as np

from .data import FEATURE_GROUPS, RAW_FEATURES
from .model import predict_proba

# Jumlah kelompok fitur asli (8 fitur)
N_G = len(RAW_FEATURES)


def _coalition_masks() -> np.ndarray:
    """
    Membangkitkan seluruh 256 kombinasi biner untuk 8 fitur:
    Setiap baris adalah vektor biner panjang 8, misal: [0, 0, 0, ..., 0] s.d. [1, 1, 1, ..., 1].
    Nilai 1 berarti fitur tersebut aktif (memakai nilai pasien x),
    Nilai 0 berarti fitur tidak aktif (memakai nilai rata-rata baseline populasi).
    """
    return np.array(list(product([0, 1], repeat=N_G)), dtype=np.int8)  # Matriks berukuran (256, 8)


# Pra-kalkulasi 256 kombinasi masker koalisi saat modul dimuat
_MASKS = _coalition_masks()


def _mix(x: np.ndarray, baseline: np.ndarray, mask_row: np.ndarray) -> np.ndarray:
    """
    Menyusun vektor input sintetis berukuran 15 kolom berdasarkan koalisi:
    - Jika mask_row[g] == 1: kolom fitur g diisi oleh nilai pasien asli x.
    - Jika mask_row[g] == 0: kolom fitur g diisi oleh nilai baseline populasi.
    """
    out = baseline.copy()
    for g, name in enumerate(RAW_FEATURES):
        if mask_row[g]:
            cols = FEATURE_GROUPS[name]
            out[cols] = x[cols]
    return out


def coalition_values(params: np.ndarray, x: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """
    Mengevaluasi probabilitas output model untuk ke-256 kombinasi koalisi secara batch.
    Mengembalikan array 1D float64 v berukuran (256,), di mana v[S] = f(x_S).
    """
    batch = np.stack([_mix(x, baseline, m) for m in _MASKS]).astype(np.float32)
    return predict_proba(params, batch).astype(np.float64)


def exact_shap(params: np.ndarray, x: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    r"""
    Menghitung Shapley Value eksak (phi) untuk setiap 8 fitur klinis asli.
    
    Formula Klasik Shapley:
      phi_i = sum_{S subset N \ {i}} [ (|S|! * (|N| - |S| - 1)!) / |N|! ] * [ v(S union {i}) - v(S) ]
      
    Arti Fisik:
      - phi_i > 0: Fitur tersebut menaikkan risiko diabetes pasien (berkontribusi negatif pada kesehatan).
      - phi_i < 0: Fitur tersebut menurunkan risiko diabetes pasien (faktor pelindung/protektif).
    """
    v = coalition_values(params, x, baseline)
    # Peta indeks dari tuple masker biner ke nomor indeks baris
    index = {tuple(m): i for i, m in enumerate(_MASKS)}
    phi = np.zeros(N_G)
    nf = factorial(N_G)  # 8! = 40.320

    # Iterasi untuk setiap fitur g dari 8 fitur
    for g in range(N_G):
        # Iterasi seluruh koalisi S yang TIDAK memuat fitur g (m[g] == 0)
        for i, m in enumerate(_MASKS):
            if m[g]:
                continue
            s = int(m.sum())  # Ukuran subset koalisi |S|
            # Bobot kombinatorial Shapley
            w = factorial(s) * factorial(N_G - s - 1) / nf
            
            # Buat koalisi baru yang menyertakan fitur g: S union {g}
            m2 = m.copy()
            m2[g] = 1
            
            # Tambahkan kontribusi marjinal: w * [ v(S union {g}) - v(S) ]
            phi[g] += w * (v[index[tuple(m2)]] - v[i])
            
    return phi


def baseline_from(X_val: np.ndarray) -> np.ndarray:
    """
    Menghitung vektor baseline populasi sebagai nilai rata-rata dari data validasi (ruang 15 fitur).
    Vektor ini dikirimkan ke aplikasi mobile bersama model global.
    """
    return X_val.mean(axis=0).astype(np.float32)

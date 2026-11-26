"""
===================================================================================
MODUL AGREGASI PEMBARUAN MODEL GLOBAL (flsys/aggregation.py)
===================================================================================
Modul ini bertugas menggabungkan pembaruan model lokal (deltas) yang dikirim oleh
sejumlah klien menjadi satu pembaruan model global (global delta).

METODE AGREGASI YANG DIDUKUNG:
1. 'fedavg' (Standar Federated Averaging):
   Rata-rata terbobot berdasarkan jumlah sampel data klien:
     Delta_global = sum( (n_k / N_total) * Delta_k )
   Kelemahan: Rentan jika klien jahat mengklaim n_k sangat besar untuk membajak model.

2. 'trimmed_mean' (Robust Aggregation):
   Untuk setiap koordinat parameter, sistem membuang sejumlah k nilai terendah dan
   k nilai tertinggi (outliers), kemudian merata-ratakan nilai yang tersisa.
   Tujuan: Mencegah serangan pemalsuan model (*model poisoning / Byzantine attack*).

3. 'median' (Coordinate-wise Median):
   Mengambil nilai median untuk setiap dimensi parameter. Sangat tangguh terhadap
   manipulasi ekstrem dari sebagian kecil klien jahat.
===================================================================================
"""

from __future__ import annotations

import numpy as np

# Daftar algoritma agregasi yang valid
METHODS = ("fedavg", "trimmed_mean", "median")


def cap_examples(ns: list[int], max_examples: int) -> list[float]:
    """
    Membatasi nilai bobot klaim jumlah data lokal klien (n_k) dengan nilai batas atas (max_examples).
    Jika max_examples = 0, pembatasan tidak aktif (nilai asli digunakan).
    
    Tujuan: Mencegah satu klien memanipulasi agregasi dengan mengaku memiliki jutaan data.
    """
    if max_examples and max_examples > 0:
        return [float(min(n, max_examples)) for n in ns]
    return [float(n) for n in ns]


def aggregate_deltas(
    deltas: list[np.ndarray],
    weights: list[float],
    method: str = "fedavg",
    trim_ratio: float = 0.2,
) -> np.ndarray:
    """
    Mengagregasi daftar vektor pembaruan parameter (deltas) dari m klien.
    
    Parameter:
      - deltas: Daftar array 1D float pembaruan lokal dari tiap klien
      - weights: Bobot kontribusi tiap klien (biasanya jumlah sampel n_k)
      - method: Algoritma agregasi ('fedavg', 'trimmed_mean', atau 'median')
      - trim_ratio: Rasio pemotongan nilai ekstrem untuk trimmed_mean (default: 0.2 = 20%)
      
    Mengembalikan:
      - Array 1D float32 vektor pembaruan model global
    """
    # Validasi parameter input
    if method not in METHODS:
        raise ValueError(f"Metode agregasi '{method}' tidak valid. Pilihan: {METHODS}")
    if not deltas:
        raise ValueError("Daftar deltas pembaruan klien tidak boleh kosong")
    if len(deltas) != len(weights):
        raise ValueError("Jumlah vektor delta dan bobot klien harus sama")
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError("trim_ratio harus berada di rentang [0.0, 0.5)")

    # Susun daftar delta menjadi matriks 2D berukuran (m_klien, total_parameter)
    stack = np.stack([np.asarray(d, dtype=np.float64) for d in deltas])
    m = stack.shape[0]  # Jumlah klien yang berpartisipasi

    # 1. Metode FedAvg: Rata-rata terbobot n_k
    if method == "fedavg":
        w = np.asarray(weights, dtype=np.float64)
        tot = float(w.sum())
        if tot <= 0:
            raise ValueError("Total jumlah bobot klien harus lebih besar dari 0")
        # Kalikan setiap baris dengan bobot ternormalisasi (w / tot), lalu jumlahkan
        out = (stack * (w / tot)[:, None]).sum(axis=0)

    # 2. Metode Median: Ambil nilai tengah untuk setiap parameter
    elif method == "median":
        out = np.median(stack, axis=0)

    # 3. Metode Trimmed Mean: Potong nilai ekstrem terendah dan tertinggi
    else:
        k = int(np.floor(trim_ratio * m))  # Jumlah elemen ekstrem yang dibuang di tiap ujung
        if m < 3 or k == 0:
            # Jika jumlah klien kurang dari 3 atau k=0, kembali ke rata-rata biasa
            out = stack.mean(axis=0)
        else:
            # Urutkan nilai di setiap kolom parameter dari terkecil ke terbesar
            srt = np.sort(stack, axis=0)
            # Buang k nilai terkecil dan k nilai terbesar, lalu hitung rata-ratanya
            out = srt[k : m - k].mean(axis=0)

    return out.astype(np.float32)

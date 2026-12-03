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
from statistics import NormalDist
from sklearn.cluster import HDBSCAN
from sklearn.metrics.pairwise import cosine_distances

import numpy as np

# Daftar algoritma agregasi yang valid
METHODS = ("fedavg", "trimmed_mean", "median", "flame")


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

    # 3. Metode FLAME: Klasterisasi kosinus HDBSCAN + adaptive L2 clipping
    elif method == "flame":
        out, _ = flame_aggregate(deltas)
        return out

    # 4. Metode Trimmed Mean: Potong nilai ekstrem terendah dan tertinggi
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


def flame_aggregate(
    deltas: list[np.ndarray],
) -> tuple[np.ndarray, list[int]]:
    """Adaptasi FLAME (USENIX Security 2022) untuk FedCaretex.

    Mengembalikan (aggregated_delta, flagged_indices):
    - flagged_indices berisi indeks klien yang terdeteksi outlier oleh HDBSCAN
      (bisa diteruskan ke circuit breaker / revokeClient pada AuditTrail).
    """
    stack = np.stack([np.asarray(d, dtype=np.float64) for d in deltas])
    m = stack.shape[0]
    if m < 3:
        return stack.mean(axis=0).astype(np.float32), []
    
    # 1. Pairwise cosine distance
    cos_dist = np.clip(cosine_distances(stack), 0.0, 2.0)
    
    # 2. HDBSAN untuk isolasi klaster klien jujur (benign cluster)
    clusterer = HDBSCAN(
        metric="precomputed",
        min_samples=1,
        min_cluster_size=(m // 2) + 1,
        allow_single_cluster=True,
    ).fit(cos_dist)
    labels = clusterer.labels_
    
    # Ambil klaster terbesar yang bukan noise (-1)
    valid_labels = [lb for lb in set(labels) if lb != -1]
    if valid_labels:
        benign_label = max(valid_labels, key=lambda lb: int((labels == lb).sum()))
        benign_idx = [i for i, lb in enumerate(labels) if lb == benign_label]
        flagged_idx = [i for i, lb in enumerate(labels) if lb != benign_label]
    else:
        benign_idx = list(range(m))
        flagged_idx = []
        
    # 3. Adaptive L2 norm clipping memakai median norma semua klien
    norms = np.linalg.norm(stack, axis=1) + 1e-12
    clip_bound = float(np.median(norms))
    
    clipped = []
    for i in benign_idx:
        scale = min(1.0, clip_bound / norms[i])
        clipped.append(stack[i] * scale)
    
    out = np.mean(clipped, axis=0)
    return out.astype(np.float32), flagged_idx

def alie_attack(
    benign_deltas: list[np.ndarray],
    n_total: int,
    n_malicious: int,
) -> np.ndarray:
    """Serangan 'A Little Is Enough' (Baruch et al., NeurIPS 2019) — adaptasi alie.py.
    Dirancang untuk lolos dari trimmed_mean/median dengan menggeser mu - z_max * std.
    """
    stack = np.stack([np.asarray(d, dtype=np.float64) for d in benign_deltas])
    s = np.floor(n_total / 2 + 1) - n_malicious
    cdf_val = max(0.51, min(0.9999, (n_total - n_malicious - s) / max(1, n_total - n_malicious)))
    z_max = NormalDist().inv_cdf(cdf_val)
    mu = stack.mean(axis=0)
    std = stack.std(axis=0)
    return (mu - z_max * std).astype(np.float32)

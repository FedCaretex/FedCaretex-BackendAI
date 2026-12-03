"""
===================================================================================
MODUL DIFFERENTIAL PRIVACY TINGKAT KLIEN (flsys/dp.py)
===================================================================================
Modul ini mengimplementasikan mekanisme Differential Privacy (DP) berbasis Gaussian
pada pembaruan parameter model (delta_i = w_i - w_global).

PROSES DILAKUKAN LOKAL PADA KLIEN:
1. Clipping Norma L2 (Sensitivitas Pembatas C):
     delta_i <- delta_i * min(1, C / ||delta_i||_2)
   Tujuan: Memastikan tidak ada satu klien pun yang memiliki pengaruh gradien tak
   terbatas yang dapat membocorkan keberadaan datanya (*membership inference*).

2. Penambahan Derau Gaussian (Gaussian Noise Perturbation):
     delta_i <- delta_i + N(0, (sigma * C)^2 * I)
   Tujuan: Menyelubungi kontribusi individu di balik derau acak yang terukur matematis.

3. Akuntansi Privasi (Privacy Accountant via Rényi Differential Privacy / RDP):
   Menghitung total jaminan privasi formal (epsilon, delta) setelah T ronde FL
   menggunakan komposisi Gaussian Mechanism RDP tanpa amplifikasi subsampling.
===================================================================================
"""

from __future__ import annotations

import math
import numpy as np


def clip_update(delta: np.ndarray, clip_norm: float) -> tuple[np.ndarray, float]:
    """
    Memotong (clip) vektor pembaruan parameter delta jika panjang norma L2-nya melebihi clip_norm (C).
    
    Formula:
      norm = ||delta||_2 = sqrt(sum(delta_j^2))
      scale = min(1.0, C / norm)
      delta_clipped = delta * scale
      
    Mengembalikan:
      - delta_clipped: Vektor pembaruan yang normanya terjamin <= clip_norm
      - norm: Panjang norma L2 asli sebelum dipotong (berguna untuk diagnostik clipping)
    """
    
    # Pembatasan pengaruh (Sensitivitas C)
    norm = float(np.linalg.norm(delta))
    # Skala pemotong (ditambahkan 1e-12 untuk menghindari pembagian dengan nol)
    scale = min(1.0, clip_norm / (norm + 1e-12))
    return (delta * scale).astype(np.float32), norm


def add_gaussian_noise(
    delta: np.ndarray, clip_norm: float, noise_multiplier: float, rng: np.random.Generator
) -> np.ndarray:
    """
    Menyuntikkan derau acak Gaussian berparameter sigma (noise_multiplier) ke dalam vektor parameter:
      Noise ~ N(0, (sigma * C)^2 * I)
      
    Parameter:
      - delta: Vektor pembaruan lokal yang telah di-clip
      - clip_norm: Batas sensitivitas C
      - noise_multiplier: Pengali derau sigma (misal: 0.25, 0.5, 1.0)
      - rng: Generator bilangan acak NumPy
    """
    if noise_multiplier <= 0:
        return delta
    # Standar deviasi derau adalah perkalian antara pengali derau (sigma) dan batas clip (C)
    std = noise_multiplier * clip_norm
    noise = rng.normal(0.0, std, size=delta.shape)
    return (delta + noise).astype(np.float32)


def rdp_epsilon(noise_multiplier: float, rounds: int, delta: float = 1e-5) -> float:
    """
    Menghitung batas anggaran privasi formal epsilon (eps, delta)-DP menggunakan Rényi Differential Privacy (RDP).
    
    Formula:
      - RDP orde-alpha untuk satu ronde Gaussian Mechanism:
          RDP(alpha) = alpha / (2 * sigma^2)
      - Komposisi linier untuk T ronde:
          RDP_total(alpha) = T * alpha / (2 * sigma^2)
      - Konversi dari RDP ke (epsilon, delta)-DP:
          epsilon(alpha) = RDP_total(alpha) + log(1 / delta) / (alpha - 1)
      - Mengambil nilai infimum (minimum) atas seluruh kemungkinan orde alpha > 1.
      
    Catatan:
      Perhitungan ini mengasumsikan partisipasi seluruh klien di tiap ronde (tanpa subsampling),
      sehingga batas epsilon yang dihasilkan bersifat konservatif dan terbukti aman secara teoretis.
    """
    if noise_multiplier <= 0:
        return math.inf  # Jika tanpa noise (sigma = 0), tidak ada jaminan DP (epsilon tak hingga)
        
    best = math.inf
    # Daftar orde alpha yang diuji untuk menemukan nilai batas epsilon terketat (minimum)
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 256))
    
    for a in orders:
        eps = rounds * a / (2 * noise_multiplier**2) + math.log(1 / delta) / (a - 1)
        best = min(best, eps)
        
    return best

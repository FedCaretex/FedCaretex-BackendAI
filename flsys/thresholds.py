"""
===================================================================================
MODUL KALIBRASI AMBANG RISIKO KLINIS (flsys/thresholds.py)
===================================================================================
Modul ini bertugas mengalibrasi ambang batas probabilitas pada DATA VALIDASI
(bukan data uji) untuk memetakan skor probabilitas kontinu [0.0, 1.0] ke dalam
tiga kategori risiko skrining: RENDAH, SEDANG, dan TINGGI.

FILOSOFI SKRINING KESEHATAN MASYARAKAT:
1. Target Utama Skrining (Recall >= 90%):
   Dalam deteksi dini diabetes, kesalahan paling berbahaya adalah *False Negative*
   (pasien diabetes dianggap sehat sehingga tidak segera diobati). Karena itu,
   ambang bawah (low) dikunci agar model tetap menjaring minimal 90% penderita positif.

2. Kategori Risiko:
   - RENDAH : p < low (Sangat kecil kemungkinan diabetes; paling banyak 10% kasus lolos)
   - SEDANG : low <= p < high (Zona waspada; disarankan pantau gaya hidup & cek berkala)
   - TINGGI : p >= high (Probabilitas tinggi di atas ambang F1 optimal; disarankan ke faskes)
===================================================================================
"""

from __future__ import annotations

import numpy as np

# Kisi pencarian nilai ambang probabilitas dari 0.005 sampai 0.995 (199 titik evaluasi)
GRID = np.linspace(0.005, 0.995, 199)


def _pr(y: np.ndarray, p: np.ndarray, t: float) -> tuple[float, float]:
    """
    Menghitung Precision dan Recall pada nilai ambang batas t tertentu:
      - Prediksi Positif (yh) jika probabilitas p >= t
      - True Positive (TP): yh=1 dan y=1
      - False Positive (FP): yh=1 dan y=0
      - False Negative (FN): yh=0 dan y=1
      Precision = TP / (TP + FP)
      Recall = TP / (TP + FN)
    """
    yh = p >= t
    tp = float((yh & (y == 1)).sum())
    fp = float((yh & (y == 0)).sum())
    fn = float((~yh & (y == 1)).sum())
    return tp / max(tp + fp, 1.0), tp / max(tp + fn, 1.0)


def calibrate(p_val: np.ndarray, y_val: np.ndarray, target_recall: float = 0.90) -> dict:
    """
    Mengalibrasi dua ambang batas (low dan high) berbasis data validasi:
    
    1. Threshold F1 (t_f1): Ambang batas yang memaksimalkan F1-score (keseimbangan presisi & recall).
    2. Threshold Recall (t_rec): Ambang batas TERBESAR yang masih mempertahankan Recall >= target_recall (default: 90%).
    
    Mengembalikan dictionary konfigurasi ambang batas untuk digunakan oleh koordinator dan UI mobile.
    """
    p = np.asarray(p_val, dtype=np.float64)
    y = np.asarray(y_val).astype(int)
    
    if p.shape != y.shape or p.size == 0:
        raise ValueError("Array p_val dan y_val harus memiliki dimensi sama dan tidak boleh kosong")
    if y.sum() == 0:
        raise ValueError("Data validasi harus memuat setidaknya satu sampel positif diabetes")
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall harus berada di rentang (0.0, 1.0]")

    # 1. Cari ambang yang memaksimalkan F1-Score
    f1s = []
    for t in GRID:
        pr, rc = _pr(y, p, t)
        f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        f1s.append(f1)
    t_f1 = float(GRID[int(np.argmax(f1s))])

    # 2. Cari ambang tertinggi yang masih memenuhi Recall >= target_recall (90%)
    ok = [float(t) for t in GRID if _pr(y, p, t)[1] >= target_recall]
    t_rec = max(ok) if ok else float(GRID[0])

    # Ambang batas Rendah/Sedang diambil dari t_rec; Ambang batas Sedang/Tinggi diambil dari t_f1
    low = t_rec
    high = max(t_f1, t_rec)  # Menjamin agar low <= high secara konsisten

    pr_f1, rc_f1 = _pr(y, p, t_f1)
    pr_rec, rc_rec = _pr(y, p, t_rec)

    return {
        "source": "validation",
        "target_recall": target_recall,
        "n_val": int(y.size),
        "prevalence_val": float(y.mean()),
        "threshold_f1": t_f1,
        "threshold_recall": t_rec,
        "low": low,
        "high": high,
        # True jika high <= low (model sangat lemah sehingga kategori Sedang menjadi kosong)
        "degenerate": bool(high <= low),
        "at_f1": {"precision": pr_f1, "recall": rc_f1},
        "at_recall": {"precision": pr_rec, "recall": rc_rec},
    }


def category(p: float, low: float, high: float) -> str:
    """
    Mengonversi nilai probabilitas p menjadi label kategori risiko:
      - 'Rendah' : jika p < low
      - 'Sedang' : jika low <= p < high
      - 'Tinggi' : jika p >= high
    """
    return "Rendah" if p < low else ("Sedang" if p < high else "Tinggi")

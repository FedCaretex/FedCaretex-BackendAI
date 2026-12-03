"""
===================================================================================
MODUL DATA, PRAPEMROSESAN KLINIS, DAN PARTISI KLIEN FEDERASI (flsys/data.py)
===================================================================================
Modul ini bertugas menangani pemrosesan data medis pasien dari format mentah (CSV/JSON)
menjadi matriks numerik yang siap dilatih oleh neural network (MLP).

PRINSIP PRIVASI:
Normalisasi Min-Max menggunakan BATAS KLINIS TETAP (Clinical Constants), BUKAN
statistik min/max dari dataset gabungan. Hal ini krusial dalam Federated Learning
agar tidak ada kebocoran statistik populasi (*data leakage*) dari klien ke server.
Konstanta batas klinis yang sama wajib dipakai secara konsisten pada aplikasi mobile.
===================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 8 Fitur Klinis Asli dari Diabetes Prediction Dataset (urutan harus tetap sama)
# Dipakai juga secara konsisten oleh modul SHAP dan aplikasi mobile Flutter
RAW_FEATURES = [
    "gender",              # Jenis kelamin: Female, Male, Other
    "age",                 # Usia pasien (tahun)
    "hypertension",        # Riwayat hipertensi (0: Tidak, 1: Ya)
    "heart_disease",       # Riwayat penyakit jantung (0: Tidak, 1: Ya)
    "smoking_history",     # Riwayat merokok (6 kategori)
    "bmi",                 # Indeks Massa Tubuh (kg/m^2)
    "HbA1c_level",         # Kadar Hemoglobin terglikasi (%)
    "blood_glucose_level", # Kadar glukosa darah sewaktu (mg/dL)
]

# Kategori untuk fitur teks gender
GENDER_CATS = ["Female", "Male", "Other"]

# Kategori untuk fitur riwayat merokok
SMOKING_CATS = ["No Info", "never", "former", "current", "not current", "ever"]

# Batas normalisasi klinis tetap untuk Min-Max:
# Nilai di luar rentang ini akan dipotong (clipping) agar model tahan terhadap data pencilan (outliers).
# Rumus Min-Max Normalization: x_norm = (x - lo) / (hi - lo)
FEATURE_BOUNDS = {
    "age": (0.0, 100.0),            # Usia minimum 0 tahun, maksimum 100 tahun
    "bmi": (10.0, 100.0),           # BMI minimum 10, maksimum 100 kg/m^2
    "HbA1c_level": (3.5, 9.0),      # HbA1c minimum 3.5%, maksimum 9.0%
    "blood_glucose_level": (80.0, 300.0), # Glukosa minimum 80 mg/dL, maksimum 300 mg/dL
}

# Kelompok fitur numerik kontinu
NUMERIC = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]

# Kelompok fitur biner
BINARY = ["hypertension", "heart_disease"]

# Daftar seluruh kolom setelah One-Hot Encoding:
# 4 Numerik + 2 Biner + 3 Gender + 6 Smoking = Total 15 Kolom
ENCODED_COLUMNS = (
    NUMERIC
    + BINARY
    + [f"gender={c}" for c in GENDER_CATS]
    + [f"smoking_history={c}" for c in SMOKING_CATS]
)
N_FEATURES = len(ENCODED_COLUMNS)  # Nilai pasti: 15 fitur

# Pemetaan fitur asli (8 fitur) ke indeks kolom encoded (15 kolom).
# Ini sangat penting untuk kalkulasi SHAP agar variabel one-hot dievaluasi bersamaan sebagai 1 kesatuan.
FEATURE_GROUPS: dict[str, list[int]] = {}
for _f in RAW_FEATURES:
    FEATURE_GROUPS[_f] = [
        i for i, c in enumerate(ENCODED_COLUMNS) if c == _f or c.startswith(_f + "=")
    ]


def preprocess(df: pd.DataFrame) -> np.ndarray:
    """
    Mengubah DataFrame (berisi 8 fitur asli) menjadi matriks numerik float32 berukuran (N, 15).
    
    Langkah:
    1. Fitur numerik di-clip ke batas klinis, lalu diskalakan ke rentang [0.0, 1.0].
    2. Fitur biner dikonversi ke float32 (0.0 atau 1.0).
    3. Fitur kategorik diubah menjadi One-Hot binary indicator.
    """
    n = len(df)
    X = np.zeros((n, N_FEATURES), dtype=np.float32)
    
    # 1. Normalisasi Min-Max untuk 4 fitur numerik
    for f in NUMERIC:
        lo, hi = FEATURE_BOUNDS[f]
        # Potong nilai jika di bawah batas bawah atau di atas batas atas klinis
        v = np.clip(df[f].to_numpy(dtype=np.float64), lo, hi)
        # Skalakan ke [0, 1]
        X[:, ENCODED_COLUMNS.index(f)] = (v - lo) / (hi - lo)
        
    # 2. Fitur biner langsung dimasukkan
    for f in BINARY:
        X[:, ENCODED_COLUMNS.index(f)] = df[f].to_numpy(dtype=np.float32)
        
    # 3. One-hot encoding untuk kategori gender (3 kolom)
    for c in GENDER_CATS:
        X[:, ENCODED_COLUMNS.index(f"gender={c}")] = (df["gender"] == c).to_numpy()
        
    # 4. One-hot encoding untuk riwayat merokok (6 kolom)
    for c in SMOKING_CATS:
        X[:, ENCODED_COLUMNS.index(f"smoking_history={c}")] = (
            df["smoking_history"] == c
        ).to_numpy()
        
    return X


# Pembuatan data tiruan (Untuk tes & demo)
def make_synthetic_diabetes(n: int = 20000, seed: int = 0) -> pd.DataFrame:
    """
    Menghasilkan data SINTETIS dengan skema yang persis sama dengan Diabetes Prediction Dataset.
    HANYA digunakan untuk uji alur cepat (smoke test / pipeline testing).
    Prevalensi kasus positif dibuat ~8-9% agar menyerupai data riil.
    """
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(42, 22, n), 0.08, 80).round(2)
    gender = rng.choice(GENDER_CATS, n, p=[0.58, 0.41, 0.01])
    smoking = rng.choice(SMOKING_CATS, n, p=[0.35, 0.35, 0.09, 0.09, 0.06, 0.06])
    bmi = np.clip(rng.normal(27.3, 6.5, n), 10.01, 95.69).round(2)
    hba1c = rng.choice([3.5, 4.0, 4.5, 5.0, 5.7, 6.0, 6.2, 6.5, 6.6, 6.8, 7.0, 7.5, 8.2, 9.0], n)
    glucose = rng.choice(
        [80, 85, 90, 100, 126, 130, 140, 145, 155, 158, 160, 200, 240, 260, 280, 300], n
    )
    hyp = (rng.random(n) < 0.04 + 0.12 * (age > 50)).astype(int)
    heart = (rng.random(n) < 0.02 + 0.08 * (age > 60)).astype(int)
    
    # Logit probabilitas diabetes berdasarkan korelasi klinis realistis
    # Makin tinggi hba1c, glucose, bmi, age makin besar nilai z
    z = (
        -7.6
        + 1.1 * (hba1c - 5.7)
        + 0.035 * (glucose - 140) / 1.0 * 0.3
        + 0.03 * (bmi - 27)
        + 0.02 * (age - 40)
        + 0.5 * hyp
        + 0.6 * heart
    )
    
    # Mengubah skor z menjadi probabilitas antara 0 sampai 1 (fungsi Sigmoid)
    p = 1 / (1 + np.exp(-(z + 4.0)))
    
    # Melempar angka acak [0, 1): jika lebih kecil dari p, pasien diberi label 1 (diabetes), selain itu 0 (sehat)
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame(
        {
            "gender": gender,
            "age": age,
            "hypertension": hyp,
            "heart_disease": heart,
            "smoking_history": smoking,
            "bmi": bmi,
            "HbA1c_level": hba1c,
            "blood_glucose_level": glucose,
            "diabetes": y,
        }
    )


# Pintu utama pemuatan data
def load_dataset(csv_path: str | None, seed: int = 0, n_synth: int = 20000):
    """
    Memuat dataset dari file CSV riil atau membangkitkan data sintetis jika path bernilai None.
    Mengembalikan tuple: (X, y, data_source)
      - X: Matriks float32 (N, 15) hasil preprocessing
      - y: Label target biner float32 (N,) (0: Tidak Diabetes, 1: Diabetes)
      - data_source: String penanda ('real' atau 'synthetic')
    """
    if csv_path is None:
        df = make_synthetic_diabetes(n_synth, seed)
        source = "synthetic"
    else:
        df = pd.read_csv(csv_path)
        # Validasi kelengkapan seluruh kolom
        missing = [c for c in RAW_FEATURES + ["diabetes"] if c not in df.columns]
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {missing}")
        # Hapus baris yang memiliki nilai kosong (missing values)
        df = df.dropna(subset=RAW_FEATURES + ["diabetes"]).reset_index(drop=True)
        source = "real"
    return preprocess(df), df["diabetes"].to_numpy(dtype=np.float32), source


@dataclass
class Splits:
    """Struktur data penampung partisi Stratified Split (Train, Validation, Test)."""
    X_train: np.ndarray # Dibagi ke klien FL untuk melatih bobot model
    y_train: np.ndarray # Dibagi ke klien FL untuk melatih bobot model
    X_val: np.ndarray # Dipakai untuk mengkalibrasi ambang kategori risiko (Rendah/Sedang/Tinggi)
    y_val: np.ndarray # Dipakai untuk mengkalibrasi ambang kategori risiko (Rendah/Sedang/Tinggi)
    X_test: np.ndarray # Dikunci rapat sampai akhir untuk mengatur akurasi/AUC/F1 tanpa data leakage
    y_test: np.ndarray # Dikunci rapat sampai akhir untuk mengatur akurasi/AUC/F1 tanpa data leakage


# Pembagian data bertingkat
def stratified_split(X, y, seed=0, val_frac=0.15, test_frac=0.15) -> Splits:
    """
    Membagi dataset secara bertingkat (Stratified Split) agar proporsi penderita diabetes (8,5%)
    tetap identik di data Latih (70%), data Validasi (15%), dan data Uji (15%).
    """
    rng = np.random.default_rng(seed)
    idx_tr, idx_va, idx_te = [], [], []
    
    # Proses terpisah untuk kelas 0 (sehat) dan kelas 1 (diabetes)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_te = int(len(idx) * test_frac)
        n_va = int(len(idx) * val_frac)
        idx_te.append(idx[:n_te])
        idx_va.append(idx[n_te : n_te + n_va])
        idx_tr.append(idx[n_te + n_va :])
        
    tr, va, te = (np.concatenate(i) for i in (idx_tr, idx_va, idx_te))
    # Acak kembali urutan indeks gabungan
    for a in (tr, va, te):
        rng.shuffle(a)
    return Splits(X[tr], y[tr], X[va], y[va], X[te], y[te])


# Bagi data ke klien secara merata (kondisi ideal)
def partition_iid(n: int, k: int, seed: int = 0) -> list[np.ndarray]:
    """
    Membagi data latih ke sejumlah k klien virtual secara Independent and Identically Distributed (IID).
    Jumlah data dan proporsi kelas antar-klien terdistribusi seragam dan seimbang.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n) # Mengacak seluruh indeks data latih (0 sampai n-1)
    return [a for a in np.array_split(idx, k)] 


# Bagi data secara timpang/Non-IID (kondisi dunia nyata)
def partition_dirichlet(
    y: np.ndarray, k: int, alpha: float, seed: int = 0, min_size: int = 20
) -> list[np.ndarray]:
    """
    Membagi data latih ke sejumlah k klien virtual secara Non-IID (Label-Skew).
    Proporsi kelas tiap klien ditentukan oleh distribusi Dirichlet berparameter alpha (alpha = 0.5):
      - Semakin kecil nilai alpha, distribusi data antar klien semakin heterogen dan timpang.
      - Menyimulasikan kondisi nyata smartphone di mana sebagian pengguna sehat dan sebagian memiliki riwayat klinis.
    Memastikan setiap klien memiliki minimal min_size sampel (default: 20 data).
    """
    rng = np.random.default_rng(seed)
    for _ in range(200):  # Ulangi pencarian partisi hingga memenuhi syarat min_size
        parts = [[] for _ in range(k)]
        for cls in np.unique(y): # Proses kelas 0 dan kelas 1 secara terpisah
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            # Bangkitkan proporsi pembagian kelas berdasarkan Dirichlet Distribution
            props = rng.dirichlet([alpha] * k)
            cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            for j, chunk in enumerate(np.split(idx, cuts)):
                parts[j].extend(chunk.tolist())
        # Cek apakah setiap klien memenuhi syarat jumlah data minimum
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p)) for p in parts]
            
    raise RuntimeError(
        "Gagal membuat partisi Dirichlet dengan ukuran minimum; naikkan nilai alpha atau kurangi jumlah klien k."
    )

"""
===================================================================================
MODUL ARSITEKTUR MODEL NEURAL NETWORK (MLP) & PELATIHAN LOKAL (flsys/model.py)
===================================================================================
Modul ini mengimplementasikan Multi-Layer Perceptron (MLP) murni menggunakan NumPy:
  Arsitektur: 15 (Input) -> 32 (Hidden 1) -> 16 (Hidden 2) -> 1 (Output Sigmoid)
  Backpropagation & Optimasi SGD dihitung secara manual tanpa TensorFlow/PyTorch.

ALASAN PENGGUNAAN NUMPY MURNI:
1. Kesesuaian 1:1 dengan Mobile: Arsitektur dan formulanya dapat ditulis ulang persis
   di Dart/Flutter agar aplikasi mobile dapat melakukan inferensi & training on-device.
2. Determinisme Serialisasi: Urutan bobot tersusun rapi dalam 1 array 1D float32
   sehingga kalkulasi hash kriptografis SHA-256 selalu konsisten dan deterministik.
3. Sangat Ringan: Hanya memiliki 1.057 parameter (~4.236 byte), ideal untuk smartphone.
===================================================================================
"""

from __future__ import annotations

import numpy as np

# Konfigurasi dimensi layer:
# 15 fitur input -> Hidden 1 (32 neuron) -> Hidden 2 (16 neuron) -> Output (1 probabilitas)
LAYERS = (15, 32, 16, 1)


def param_shapes(layers=LAYERS):
    """
    Menghitung bentuk (shape) matriks bobot (W) dan vektor bias (b) untuk setiap layer.
    Contoh untuk LAYERS=(15, 32, 16, 1):
      - Layer 1: W1 berukuran (15, 32), b1 berukuran (32,)
      - Layer 2: W2 berukuran (32, 16), b2 berukuran (16,)
      - Layer 3: W3 berukuran (16, 1),  b3 berukuran (1,)
    """
    shapes = []
    for a, b in zip(layers[:-1], layers[1:]):
        shapes.append((a, b))  # Bentuk matriks Bobot (W)
        shapes.append((b,))    # Bentuk vektor Bias (b)
    return shapes


def n_params(layers=LAYERS) -> int:
    """
    Menghitung total seluruh parameter skalar (bobot + bias) dalam model.
    Perhitungan: (15*32 + 32) + (32*16 + 16) + (16*1 + 1) = 512 + 528 + 17 = 1.057 parameter.
    """
    return int(sum(int(np.prod(s)) for s in param_shapes(layers)))


def init_params(seed: int = 0, layers=LAYERS) -> np.ndarray:
    """
    Menginisialisasi parameter model awal secara deterministik berdasarkan seed.
    - Bobot (W) diinisialisasi dengan metode He Normal: N(0, sqrt(2 / n_in)), sangat cocok untuk ReLU.
    - Bias (b) diinisialisasi dengan nilai 0.
    Mengembalikan array 1 dimensi (flat) bertipe float32.
    """
    rng = np.random.default_rng(seed)
    chunks = []
    for a, b in zip(layers[:-1], layers[1:]):
        # He Initialization: variansi = 2.0 / jumlah input neuron (a)
        W = rng.normal(0, np.sqrt(2.0 / a), size=(a, b))
        chunks.append(W.ravel())  # Ratakan matriks W menjadi 1D
        chunks.append(np.zeros(b))  # Bias awal bernilai nol
    # Gabungkan semua W dan b menjadi satu vektor parameter 1D tunggal
    return np.concatenate(chunks).astype(np.float32)


def unpack(flat: np.ndarray, layers=LAYERS):
    """
    Membongkar (deserialize) vektor 1D flat parameter kembali menjadi daftar pasangan matriks (W, bias)
    untuk setiap layer neural network.
    """
    out, i = [], 0
    for a, b in zip(layers[:-1], layers[1:]):
        # Ambil potongan elemen untuk matriks bobot W berukuran (a, b)
        W = flat[i : i + a * b].reshape(a, b)
        i += a * b
        # Ambil potongan elemen untuk vektor bias b berukuran (b,)
        bias = flat[i : i + b]
        i += b
        out.append((W, bias))
    return out


def _sigmoid(z):
    """
    Fungsi aktivasi Sigmoid: sigma(z) = 1 / (1 + exp(-z)).
    Dilengkapi np.clip(-40, 40) untuk mencegah overflow numerik pada nilai ekstrem.
    """
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def predict_proba(flat: np.ndarray, X: np.ndarray, layers=LAYERS) -> np.ndarray:
    """
    Melakukan Feed-Forward untuk menghasilkan nilai probabilitas kelas positif diabetes [0, 1].
    - Layer tersembunyi menggunakan aktivasi ReLU: max(h @ W + b, 0).
    - Layer terakhir menggunakan aktivasi Sigmoid: _sigmoid(h @ W + b).
    """
    h = X.astype(np.float32)
    ps = unpack(flat, layers)
    # Feedforward melalui hidden layer 1 dan hidden layer 2 dengan aktivasi ReLU
    for W, b in ps[:-1]:
        h = np.maximum(h @ W + b, 0.0)
    # Layer output terakhir dengan aktivasi Sigmoid 
    W, b = ps[-1]
    
    # Menghasilkan probabilitas diabetes di rentang [0,1]
    return _sigmoid(h @ W + b).ravel()


def _loss_grad(flat, X, y, pos_weight, layers=LAYERS):
    """
    Menghitung Binary Cross-Entropy Loss dan gradien analitiknya terhadap seluruh parameter model.
    Mendukung pos_weight untuk menangani ketidakseimbangan kelas (imbalanced data):
      Loss = - 1/N * sum( w_i * [ y_i * log(p_i) + (1 - y_i) * log(1 - p_i) ] )
    Gradien dihitung mundur (backpropagation) lapis demi lapis menggunakan aturan rantai (chain rule).
    """
    ps = unpack(flat, layers)
    acts, pre = [X], []  # Menyimpan nilai aktivasi pasca-ReLU dan pra-aktivasi (z)
    h = X
    
    # 1. Forward Pass
    for W, b in ps[:-1]:
        z = h @ W + b
        pre.append(z)
        h = np.maximum(z, 0.0)  # ReLU
        acts.append(h)
    W, b = ps[-1]
    p = _sigmoid(h @ W + b).ravel()  # Probabilitas prediksi (0.0 sampai 1.0)
    
    # 2. Perhitungan Loss dengan pembobotan kelas minoritas (pos_weight)
    w = np.where(y > 0.5, pos_weight, 1.0)
    eps = 1e-7  # Mencegah log(0)
    loss = -np.mean(w * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    
    # 3. Backward Pass (Aturan Rantai Kalkulus)
    # dLoss / dLogit untuk Sigmoid BCE: dz = w * (p - y) / N
    dz = (w * (p - y) / len(y))[:, None]
    grads = [None] * len(ps)
    
    # Gradien pada layer output terakhir: dW = A^T @ dz, db = sum(dz)
    grads[-1] = (acts[-1].T @ dz, dz.sum(0))
    dh = dz @ ps[-1][0].T  # Propagasi gradien mundur ke hidden layer sebelumnya
    
    # Propagasi mundur melalui hidden layers
    for li in range(len(ps) - 2, -1, -1):
        dzl = dh * (pre[li] > 0)  # Turunan dari ReLU: bernilai 1 jika z > 0, selain itu 0
        grads[li] = (acts[li].T @ dzl, dzl.sum(0))
        if li > 0:
            dh = dzl @ ps[li][0].T  # Teruskan ke layer sebelumnya
            
    # Gabungkan seluruh gradien matriks W dan bias b menjadi satu vektor flat 1D
    g = np.concatenate([np.concatenate([gw.ravel(), gb]) for gw, gb in grads])
    return float(loss), g.astype(np.float32)


def train_local(
    flat0: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    prox_mu: float = 0.0,
    w_global: np.ndarray | None = None,
    layers=LAYERS,
) -> np.ndarray:
    """
    Pelatihan lokal klien menggunakan Mini-Batch SGD dengan pembobotan kelas otomatis.
    
    MENDUKUNG DUA MODE:
    1. Standar FedAvg: prox_mu = 0.0. Update murni mengikuti gradien data lokal klien.
    2. FedProx: prox_mu > 0.0.
       Fungsi objektif lokal ditambahkan regularisasi proksimal:
         f_k(w) + (mu / 2) * ||w - w_global||^2
       Gradien disesuaikan menjadi:
         grad_total = grad_loss + mu * (w - w_global)
       Tujuan: Mencegah 'client drift' (bobot klien melenceng terlalu jauh) pada data Non-IID.
    """
    rng = np.random.default_rng(seed)
    w = flat0.copy()
    
    # Hitung bobot kelas untuk menangani ketimpangan data lokal
    npos = float((y > 0.5).sum())
    nneg = float(len(y) - npos)
    pos_weight = (nneg / npos) if npos > 0 else 1.0
    pos_weight = float(np.clip(pos_weight, 1.0, 20.0))  # Batasi bobot kelas maksimal 20x
    
    ref = w_global if w_global is not None else flat0
    
    # Loop pelatihan lokal per epoch
    for _ in range(epochs):
        order = rng.permutation(len(y))  # Acak urutan sampel tiap epoch
        # Loop per mini-batch
        for s in range(0, len(y), batch_size):
            b = order[s : s + batch_size]
            _, g = _loss_grad(w, X[b], y[b], pos_weight, layers)
            # Jika FedProx aktif, tambahkan penalti proksimal terhadap model global acuan
            if prox_mu > 0:
                g = g + prox_mu * (w - ref)
            # Perbarui bobot model lokal: w = w - lr * gradien
            w = w - lr * g
            
    return w

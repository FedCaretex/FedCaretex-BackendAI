# Dokumentasi Komprehensif BackendAI FedCaretex
> **Sistem Prediksi Risiko Diabetes Melitus Tipe 2 Berbasis Explainable Federated Learning, Differential Privacy, dan Audit Trail Blockchain**

Dokumentasi ini disusun secara mendalam untuk membantu Anda memahami seluruh arsitektur, fungsi setiap modul, alur data dari file mentah hingga inferensi prediksi, serta logika matematika dan klinis di balik setiap baris kode dalam repositori `FedCaretex-BackendAI`.

---

## 1. Peta Arsitektur & Filosofi Sistem

Sistem **FedCaretex** memadukan 5 pilar utama dalam satu ekosistem:
1. **Federated Learning (FL):** Melatih model kecerdasan buatan secara terdistribusi di mana data klinis sensitif pasien tidak pernah meninggalkan perangkat lokal (smartphone).
2. **Differential Privacy (DP):** Menambahkan derau Gaussian (*Gaussian noise*) dan membatasi perubahan bobot (*gradient clipping*) agar parameter model yang dikirim ke server tidak dapat direkonstruksi untuk membocorkan data pribadi pasien (*membership inference attack*).
3. **Audit Trail Blockchain:** Mencatat hash kriptografis SHA-256 dari setiap pembaruan lokal (*local update*) dan model global ke dalam *smart contract* (EVM / Optimism L2) sebagai jejak audit yang anti-manipulasi (*tamper-proof*).
4. **Explainable AI (SHAP Eksak):** Menghitung kontribusi setiap parameter klinis secara transparan menggunakan *Shapley Values* (256 evaluasi koalisi koalisi eksak) sehingga hasil prediksi dapat dipertanggungjawabkan secara medis.
5. **Kalibrasi Ambang Skrining:** Mengonversi probabilitas mentah menjadi kategori risiko klinis (**Rendah**, **Sedang**, **Tinggi**) dengan mengunci tingkat *Recall* $\ge 90\%$ agar meminimalkan kasus positif palsu (*False Negative*).

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Lapisan Data & Prapemrosesan"]
        CSV["data/diabetes_prediction_dataset.csv (100K data)"] --> FL_DATA["flsys/data.py"]
        FL_DATA -->|"Normalisasi Batas Klinis Tetap + One-Hot"| X_ENC["15 Kolom Matriks Numerik"]
        X_ENC --> SPLIT["Stratified Split (Train 70%, Val 15%, Test 15%)"]
        SPLIT --> PART["Partisi Klien (IID / Dirichlet Non-IID)"]
    end

    subgraph FL_Training ["2. Lapisan Federated Learning & Privasi"]
        PART --> CLIENTS["flsys/fedlearn.py (Pelatihan Klien Lokal)"]
        CLIENTS --> MODEL["flsys/model.py (MLP 15→32→16→1)"]
        MODEL --> DP["flsys/dp.py (Clip Norm C + Gaussian Noise σ)"]
        DP --> SERIAL["flsys/serialize.py (Format Kanonik FLM1 + SHA-256)"]
        SERIAL --> AGG["flsys/aggregation.py (FedAvg / FedProx / Robust Trimmed)"]
    end

    subgraph Blockchain_Layer ["3. Lapisan Integritas Blockchain"]
        SERIAL -.->|"Catat Hash Update Klien"| LEDGER["flsys/ledger.py / AuditTrail.sol"]
        AGG -.->|"Catat Hash Model Global"| LEDGER
    end

    subgraph Gateway_API ["4. Gateway Server (FastAPI)"]
        AGG --> COORD["app/services/fl_service.py (FLCoordinator)"]
        COORD --> THRESH["flsys/thresholds.py (Kalibrasi Ambang Validasi)"]
        USER_REQ["Pengguna Mobile (POST /predict)"] --> ROUTER_PRED["app/routers/predict.py"]
        ROUTER_PRED --> SVC_PRED["app/services/predict_service.py"]
        SVC_PRED --> COORD
        SVC_PRED --> SHAP["flsys/shap_exact.py (256 Koalisi Eksak)"]
        SVC_PRED --> HISTORY["app/store.py (SQLite fedcaretex.db)"]
    end

    subgraph Output_Prediction ["5. Output ke Pengguna"]
        SVC_PRED --> RES["Skor Probabilitas + Kategori Risiko (Rendah/Sedang/Tinggi) + Rincian SHAP + Rekomendasi Medis"]
    end
```

---

## 2. Struktur Direktori Proyek

```
FedCaretex-BackendAI/
├── Dockerfile                   # Konfigurasi containerisasi Docker
├── requirements.txt             # Dependensi Python murni (FastAPI, NumPy, cryptography, web3, dll)
├── run_experiments.py           # Entry point eksekusi eksperimen skripsi E1-E6
├── .env.example                 # Template environment variables
├── README.md                    # Panduan ringkas instalasi dan pengujian
├── app/                         # Lapisan Web API (FastAPI) & Business Logic
│   ├── main.py                  # Entry point aplikasi FastAPI, lifecycle, CORS
│   ├── config.py                # Konfigurasi aplikasi dari environment variable
│   ├── schemas.py               # Schema Pydantic untuk validasi request & response
│   ├── security.py              # Middleware otentikasi JWT, hashing token, role
│   ├── passwords.py             # Enkripsi kata sandi (bcrypt/PBKDF2)
│   ├── store.py                 # Abstraksi database lokal SQLite (riwayat & akun)
│   ├── routers/                 # Endpoint REST API
│   │   ├── auth.py              # Registrasi, login, refresh token
│   │   ├── predict.py           # Endpoint inferensi prediksi & kalkulasi SHAP
│   │   ├── fl.py                # Endpoint sinkronisasi Federated Learning
│   │   ├── history.py           # Endpoint riwayat prediksi pasien
│   │   ├── dataset.py           # Endpoint statistik deskriptif dataset
│   │   └── audit.py             # Endpoint verifikasi integritas audit blockchain
│   └── services/                # Layanan logika bisnis inti
│       ├── fl_service.py        # Koordinator ronde FL, pendaftaran klien, agregasi
│       └── predict_service.py   # Layanan inferensi real-time, SHAP, rekomendasi
├── flsys/                       # Mesin Matematika, FL, Kriptografi, dan AI Murni
│   ├── __init__.py
│   ├── model.py                 # Arsitektur Multi-Layer Perceptron (MLP) NumPy murni
│   ├── data.py                  # Prapemrosesan klinis, normalisasi, partisi data
│   ├── fedlearn.py              # Algoritma pelatihan lokal, FedAvg, dan FedProx
│   ├── dp.py                    # Differential Privacy (clipping & Gaussian noise)
│   ├── aggregation.py           # Agregasi terbobot & opsi robust (trimmed mean, median)
│   ├── serialize.py             # Serialisasi biner deterministik FLM1 & SHA-256
│   ├── identity.py              # Kriptografi kunci publik Ed25519 (tanda tangan digital)
│   ├── ledger.py                # Abstraksi jejak audit (Simulated in-memory vs Web3 EVM)
│   ├── metrics.py               # Evaluasi metrik (Accuracy, Precision, Recall, F1, ROC-AUC)
│   ├── thresholds.py            # Kalibrasi ambang batas kategori risiko di data validasi
│   ├── shap_exact.py            # Kalkulasi nilai Shapley eksak (256 kombinasi)
│   └── experiments.py           # Runner untuk 6 skenario eksperimen skripsi (E1 - E6)
├── chain/                       # Lapisan Smart Contract & Blockchain
│   ├── contracts/
│   │   └── AuditTrail.sol       # Kontrak pintar Solidity untuk pencatatan jejak audit
│   ├── compile.ts               # Skrip kompilasi Solidity ke bytecode & ABI
│   ├── deploy-optimism.ts       # Skrip deployment kontrak ke jaringan Optimism L2
│   └── benchmark-optimism.ts    # Skrip benchmark gas dan latensi blockchain
├── data/                        # Penyimpanan data
│   ├── diabetes_prediction_dataset.csv  # Dataset klinis utama (100.000 baris)
│   └── fedcaretex.db            # Database SQLite lokal (dibuat otomatis)
├── scripts/                     # Skrip evaluasi akademis dan visualisasi
│   ├── run_all.py               # Eksekutor batch semua seed dan skenario
│   ├── make_tables.py           # Generator tabel naskah skripsi otomatis
│   ├── pima_external_eval.py    # Skrip uji validasi eksternal pada dataset Pima
│   ├── duplicate_leakage_check.py # Uji integritas duplikasi dan kebocoran data
│   └── simulate_clients.py      # Simulator klien mobile yang berinteraksi via HTTP
└── tests/                       # Test suite otomatis (74 unit & integration tests)
```

---

## 3. Bedah File per File (Setiap File dalam Proyek)

### A. Mesin Inti AI, FL & Kriptografi (`flsys/`)

#### 1. `flsys/model.py` (Arsitektur Jaringan Saraf Tiruan)
* **Tujuan:** Menyediakan model Multi-Layer Perceptron (MLP) murni menggunakan NumPy tanpa ketergantungan pada TensorFlow atau PyTorch.
* **Alasan Desain:**
  1. *Kesesuaian 1:1 dengan Mobile:* Memungkinkan logika inferensi dan pelatihan ditulis ulang di Flutter/Dart dengan bobot yang persis identik.
  2. *Determinisme Serialisasi:* Menghilangkan ketidakkonsistenan representasi bobot biner antar framework untuk perhitungan SHA-256.
  3. *Ringan:* Model hanya berukuran sekitar 1.057 parameter (~4.236 byte).
* **Konfigurasi Layer:** `LAYERS = (15, 32, 16, 1)`
  * Input layer: 15 neuron (hasil encoding 8 fitur klinis).
  * Hidden layer 1: 32 neuron, aktivasi ReLU.
  * Hidden layer 2: 16 neuron, aktivasi ReLU.
  * Output layer: 1 neuron, aktivasi Sigmoid (menghasilkan probabilitas $[0, 1]$).
* **Fungsi Kunci:**
  * `init_params(seed)`: Inisialisasi bobot menggunakan metode *He Normal* ($W \sim \mathcal{N}(0, \sqrt{2/n_{in}})$) dan bias bernilai 0.
  * `forward(params, X)`: Propagasi maju menghitung aktivasi $A_1, A_2$, dan probabilitas output $\hat{y}$.
  * `backward(params, X, y, cache)`: Propagasi balik manual untuk menghitung gradien rugi (*loss gradient*) terhadap seluruh parameter menggunakan fungsi *Binary Cross-Entropy Loss*.
  * `predict_proba(params, X)`: Menghasilkan nilai probabilitas keluaran untuk sejumlah sampel data.

#### 2. `flsys/data.py` (Prapemrosesan Data & Normalisasi Klinis)
* **Tujuan:** Mengatur pembacaan dataset, konversi fitur kategorikal ke numerik, serta normalisasi yang aman dari kebocoran privasi (*data leakage*).
* **Prinsip Batas Klinis Tetap (`FEATURE_BOUNDS`):**
  Alih-alih menggunakan `MinMaxScaler` bawaan Scikit-Learn yang mengambil nilai minimum dan maksimum dari data gabungan (yang bisa membocorkan statistik populasi ke server), sistem ini menggunakan konstanta batas klinis baku:
  * `age`: Min 0.0, Max 100.0 tahun.
  * `bmi`: Min 10.0, Max 100.0 $\text{kg/m}^2$.
  * `HbA1c_level`: Min 3.5%, Max 9.0%.
  * `blood_glucose_level`: Min 80.0, Max 300.0 mg/dL.
* **Fitur Kategorikal & Biner:**
  * `gender`: Diubah menjadi 3 kolom *one-hot* (`Female`, `Male`, `Other`).
  * `smoking_history`: Diubah menjadi 6 kolom *one-hot* (`No Info`, `never`, `former`, `current`, `not current`, `ever`).
  * `hypertension` & `heart_disease`: Kolom biner (0 atau 1).
  * **Total kolom matriks hasil proses = 15 fitur.**
* **Fungsi Kunci:**
  * `load_dataset(path)`: Membaca file CSV `diabetes_prediction_dataset.csv`.
  * `preprocess(df)`: Menerapkan pemotongan nilai (*clipping*) berdasarkan batas klinis dan menghasilkan matriks `float32` berukuran $(N, 15)$.
  * `stratified_split(X, y, seed)`: Membagi data secara seimbang (70% Train, 15% Validation, 15% Test) dengan mempertahankan rasio kelas positif diabetes (8,5%).
  * `partition_iid()`: Membagi data latih ke 10 klien secara acak seragam.
  * `partition_dirichlet()`: Membagi data latih ke 10 klien menggunakan distribusi Dirichlet ($\alpha = 0,5$) untuk menyimulasikan kondisi *Non-IID* nyata di mana jumlah sampel dan proporsi penderita diabetes pada setiap gawai sangat timpang.

#### 3. `flsys/fedlearn.py` (Algoritma Federated Learning)
* **Tujuan:** Mengatur eksekusi ronde federasi antara klien dan server.
* **Fungsi Kunci:**
  * `client_update(params, X_k, y_k, cfg)`:
    * Klien menyalin parameter model global $w_t$.
    * Melatih model secara lokal menggunakan algoritma Mini-Batch SGD selama `local_epochs` (bawaan: 2 epoch, batch size: 64, lr: 0,05).
    * Jika menggunakan **FedProx**, gradien ditambahkan penalti jarak terhadap model global: $\mu (w_{lokal} - w_{global})$.
    * Mengembalikan selisih pembaruan parameter: $\Delta w = w_{lokal} - w_{global}$.
  * `run_federated(...)`:
    * Menjalankan simulasi ronde penuh (1 s.d. 30 ronde).
    * Setiap ronde mengumpulkan update dari seluruh klien, menerapkan Differential Privacy, memverifikasi tanda tangan digital, mencatat ke *ledger*, dan melakukan agregasi.
    * Mengevaluasi model global pada set validasi dan set uji di akhir setiap ronde.
  * `run_centralized(...)`: Menjalankan pelatihan konvensional terpusat (*centralized learning*) sebagai tolok ukur (*baseline* pembanding E1).

#### 4. `flsys/dp.py` (Differential Privacy)
* **Tujuan:** Menerapkan jaminan privasi diferensial tingkat klien (*client-level DP*) agar pembaruan model tidak membocorkan data individu.
* **Mekanisme Kerja:**
  1. *Gradient Clipping ($C$):* Setiap vektor pembaruan $\Delta w$ dibatasi panjang norm $L_2$-nya agar tidak melebihi nilai ambang $C$:
     $$\Delta w' = \Delta w \cdot \min\left(1, \frac{C}{\|\Delta w\|_2}\right)$$
  2. *Gaussian Noise Addition ($\sigma$):* Ditambahkan derau acak berdistribusi normal dengan standar deviasi $\sigma \cdot C$:
     $$\Delta w_{privat} = \Delta w' + \mathcal{N}(0, \sigma^2 C^2 I)$$
  3. *Privacy Accounting:* Menghitung konsumsi anggaran privasi $(\varepsilon, \delta)$ menggunakan pendekatan Rényi Differential Privacy (RDP).

#### 5. `flsys/aggregation.py` (Agregasi Model Global)
* **Tujuan:** Menggabungkan pembaruan model dari berbagai klien menjadi satu model global baru.
* **Metode Agregasi yang Disediakan:**
  * `fedavg`: Rerata berbobot berdasarkan jumlah data klien ($n_k$):
    $$w_{t+1} = w_t + \sum_{k=1}^K \frac{n_k}{\sum n_i} \Delta w_k$$
  * `trimmed_mean`: Metode agregasi tangguh (*robust aggregation*) yang membuang $\alpha\%$ nilai ekstrem terendah dan tertinggi pada setiap dimensi parameter untuk mencegah serangan manipulasi model (*poisoning attack*).
  * `median`: Mengambil nilai tengah (*coordinate-wise median*) dari seluruh update klien.
  * `cap_examples(ns, max_examples)`: Membatasi bobot klaim jumlah sampel klien agar tidak ada satu klien yang mendominasi agregasi.

#### 6. `flsys/serialize.py` (Protokol Serialisasi Kanonik `FLM1`)
* **Tujuan:** Menjamin representasi biner model identik byte-demi-byte antara Python (Backend) dan Dart (Aplikasi Mobile Flutter).
* **Format Biner `FLM1`:**
  * `Header (4 byte):` Karakter ASCII `FLM1` (`0x46, 0x4C, 0x4D, 0x31`).
  * `Panjang Elemen (4 byte):` Jumlah parameter dalam format integer *little-endian* uint32 (nilai: 1057).
  * `Data Parameter (4228 byte):` 1057 bilangan *float32* berurutan (*little-endian*).
  * **Total Ukuran Tepat = 4.236 Byte.**
* **Fungsi Kunci:**
  * `to_canonical_bytes(flat)`: Mengubah array NumPy menjadi buffer byte `FLM1`.
  * `from_canonical_bytes(b)`: Membaca buffer byte `FLM1` kembali ke array NumPy float32.
  * `sha256_hex(b)`: Menghasilkan representasi heksadesimal hash SHA-256 dari byte tersebut.

#### 7. `flsys/identity.py` (Otentikasi Kriptografis Ed25519)
* **Tujuan:** Mencegah pemalsuan identitas klien dan manipulasi paket data update di jaringan.
* **Mekanisme:**
  * Setiap klien memiliki pasangan kunci kriptografi kurva eliptik **Ed25519** (*Public Key* & *Private Key*).
  * Identitas klien (`client_id`) didefinisikan sebagai hash SHA-256 dari *Public Key* klien.
  * Saat mengirim update, klien menandatangani pesan gabungan: $\text{Signature} = \text{Sign}(\text{round\_id} \mathbin{\Vert} \text{model\_hash})$.
  * Server memverifikasi tanda tangan ini dengan fungsi `verify_signature()`. Jika tanda tangan tidak cocok atau byte payload diubah oleh pihak ketiga, server langsung menolak update tersebut.

#### 8. `flsys/ledger.py` (Abstraksi Audit Trail Blockchain)
* **Tujuan:** Menyediakan antarmuka pencatatan jejak audit yang tidak dapat diubah (*immutable*).
* **Implementasi:**
  * `SimulatedLedger`: Hash-chain in-memory yang digunakan untuk pengujian cepat dan eksperimen simulasi tanpa memerlukan jaringan blockchain nyata.
  * `EvmLedger`: Terhubung langsung ke *smart contract* Solidity (`AuditTrail.sol`) melalui pustaka `web3.py` (mendukung node lokal, Hardhat, maupun jaringan Optimism L2).
* **Aturan Konsensus Kontrak:**
  1. Hanya mencatat hash SHA-256 dan nomor versi (tidak pernah menyimpan data pasien atau bobot model).
  2. Satu klien hanya dapat mencatat satu kali pada ronde yang sama (mencegah *double submission*).
  3. Hash bernilai kosong (`0x00...`) otomatis ditolak.

#### 9. `flsys/metrics.py` (Metrik Evaluasi Sistem Skrining)
* **Tujuan:** Menghitung metrik performa model dengan fokus klinis.
* **Metrik yang Dihitung:**
  * `Accuracy`, `Precision`, `Recall (Sensitivity)`, `F1-Score`, `ROC-AUC`.
  * `False Negative (FN):` Jumlah penderita diabetes yang salah diprediksi sebagai sehat. Dalam konteks skrining kesehatan masyarakat, **FN adalah metrik paling kritikal yang harus ditekan sekecil mungkin**.

#### 10. `flsys/thresholds.py` (Kalibrasi Ambang Batas Risiko)
* **Tujuan:** Mengubah probabilitas kontinu $[0, 1]$ menjadi kategori keputusan praktis bagi pengguna awam.
* **Mekanisme Kalibrasi pada Data Validasi:**
  1. *Ambang Skrining (Recall $\ge 90\%$):* Ditentukan sebagai batas probabilitas tertinggi yang masih mampu mendeteksi setidaknya 90% seluruh kasus positif diabetes pada data validasi.
  2. *Ambang Seimbang (F1-Optimal):* Ambang batas yang menghasilkan nilai F1-Score tertinggi.
* **Aturan Kategori Risiko:**
  * **Rendah:** Probabilitas $< \text{Ambang Recall}$.
  * **Sedang:** $\text{Ambang Recall} \le \text{Probabilitas} < \text{Ambang F1}$.
  * **Tinggi:** Probabilitas $\ge \text{Ambang F1}$.

#### 11. `flsys/shap_exact.py` (Explainable AI - SHAP Eksak)
* **Tujuan:** Menghitung nilai kontribusi atribusi fitur secara adil (*Shapley Values*) agar model tidak bersifat *black-box*.
* **Kenapa Eksak (Tanpa Aproksimasi)?**
  * Karena model hanya menggunakan 8 fitur asli, jumlah kombinasi koalisi subset fitur adalah $2^8 = 256$ koalisi.
  * 256 evaluasi model dapat dihitung dalam hitungan milidetik (~6 ms di server dan sangat ringan di smartphone).
* **Properti Efisiensi:**
  $$\sum_{i=1}^{8} \phi_i = f(x) - f(\text{baseline})$$
  Jumlah nilai SHAP seluruh fitur persis sama dengan selisih antara probabilitas prediksi pasien dengan probabilitas baseline rata-rata populasi.
* **Output:** Memberikan bobot positif (menaikkan risiko diabetes) atau negatif (menurunkan risiko diabetes) untuk setiap parameter.

#### 12. `flsys/experiments.py` (Runner Eksperimen Skripsi)
* **Tujuan:** Menjalankan 6 skenario eksperimen metodologis skripsi secara otomatis dan merekam hasilnya ke folder `results/`:
  * **E1:** Pelatihan Terpusat (*Centralized Baseline*).
  * **E2:** Federated Learning FedAvg dengan partisi IID.
  * **E3:** Federated Learning FedAvg dengan partisi Non-IID.
  * **E4:** Federated Learning FedProx dengan partisi Non-IID ($\mu$ disetel di validasi).
  * **E5:** FedProx Non-IID + Differential Privacy (variasi $\sigma = 0.25$ s.d. $2.0$).
  * **E6:** Sistem Terintegrasi Penuh (FedProx + DP $\sigma=1.0$ + Blockchain Audit Trail + SHAP).

---

### B. Lapisan REST API & Layanan Server (`app/`)

#### 1. `app/main.py`
* Merupakan titik masuk (*entry point*) aplikasi server web FastAPI.
* Menginisialisasi middleware CORS (agar aplikasi Flutter dan dashboard web dapat mengakses API).
* Menjalankan fungsi *lifespan*: memvalidasi file `.env` dan langsung menginisialisasi koordinator FL (`get_coordinator()`) saat aplikasi pertama kali dinyalakan.
* Mendaftarkan seluruh router endpoint (`auth`, `predict`, `fl`, `history`, `dataset`, `audit`).

#### 2. `app/config.py`
* Membaca dan memvalidasi variabel lingkungan (*environment variables*).
* Menentukan mode operasi: `dev` (pengembangan dengan bypass token demo) atau `prod` (wajib token JWT dan verifikasi ketat).
* Menetapkan parameter bawaan seperti batas klien per ronde (`min_clients`), algoritma FL (`algo`), serta parameter DP (`clip_norm`, `noise_multiplier`).

#### 3. `app/schemas.py`
* Mendefinisikan struktur data validasi (*Pydantic Models*) untuk permintaan (*Request*) dan respons (*Response*) API:
  * `ClinicalFeatures`: Validasi 8 fitur pasien (rentang usia $0-120$, batas BMI, format teks riwayat merokok).
  * `PredictRequest` & `PredictResponse`: Format masukan dan keluaran hasil prediksi.
  * `GlobalModelResponse`: Format distribusi model global ke gawai mobile.
  * `ClientUpdatePayload`: Format kiriman update parameter dari gawai mobile.

#### 4. `app/security.py` & `app/passwords.py`
* `passwords.py`: Mengatur *hashing* dan verifikasi kata sandi akun pengguna menggunakan algoritma kriptografi yang aman.
* `security.py`: Mengatur pembuatan token akses JWT (*JSON Web Token*), validasi masa aktif token (`TOKEN_TTL_HOURS`), serta ekstraksi identitas pengguna saat mengakses endpoint terlindungi.

#### 5. `app/store.py`
* Mengelola koneksi dan query ke basis data lokal SQLite (`data/fedcaretex.db`).
* Menyimpan tabel:
  * `users`: Data akun (id, nama, email, password hash, role).
  * `prediction_history`: Riwayat hasil skrining pasien (waktu, skor risiko, kategori, fitur paling dominan, versi model).
  * `token_revocations`: Daftar hitam (*blacklist*) token JWT yang telah *logout*.

#### 6. `app/services/fl_service.py` (Layanan Koordinator FL Server)
* Mengelola siklus hidup (*lifecycle*) pelatihan federasi di sisi server:
  * Melacak ronde yang sedang berjalan (`current_round`).
  * Menerima pendaftaran kunci publik klien mobile (`POST /fl/register`).
  * Menampung kiriman update parameter lokal klien (`POST /fl/update`).
  * Memverifikasi tanda tangan Ed25519 dan mencocokkan hash SHA-256.
  * Menolak kiriman jika klien sudah mengirim di ronde tersebut (*duplicate submission*) atau terdeteksi anomali.
  * Menjalankan agregasi otomatis begitu jumlah update mencapai kuorum minimal (`min_clients`).
  * Mencatat hash model global baru ke blockchain.

#### 7. `app/services/predict_service.py` (Layanan Inferensi & Rekomendasi Medis)
* Menghubungkan model global AI dengan permintaan pengguna:
  1. Mengambil snapshot parameter model global aktif dari `FLCoordinator`.
  2. Mengonversi data JSON klinis pengguna menjadi vektor matriks melalui `flsys/data.py`.
  3. Menghitung probabilitas risiko melalui `model.predict_proba()`.
  4. Menghitung nilai SHAP untuk 8 fitur melalui `flsys/shap_exact.py`.
  5. Mengurutkan fitur yang paling berkontribusi meningkatkan risiko diabetes.
  6. Memetakan 3 fitur risiko tertinggi ke dalam saran gaya hidup praktis (`RECOMMENDATIONS_ID`), seperti anjuran pemeriksaan lab lanjutan atau panduan aktivitas fisik.

#### 8. Router Endpoints (`app/routers/`)
* **`predict.py`:** Menyediakan `POST /api/v1/predict` untuk inferensi on-server.
* **`fl.py`:** Menyediakan:
  * `GET /fl/global-model`: Mengunduh bobot model global terbaru dalam format base64 `FLM1`, ambang risiko, dan baseline SHAP untuk inferensi mandiri di gawai mobile (*On-Device Inference*).
  * `POST /fl/register`: Mendaftarkan public key Ed25519 klien.
  * `POST /fl/update`: Mengirimkan update pelatihan lokal gawai ke server.
* **`auth.py`:** Menyediakan endpoint pendaftaran akun, login, pengecekan profil (`GET /auth/me`), dan logout.
* **`history.py`:** Menyediakan riwayat prediksi pasien, detail hasil skrining lama, serta opsi hapus riwayat.
* **`audit.py`:** Menyediakan antarmuka publik untuk memverifikasi keabsahan rekaman hash model di blockchain.
* **`dataset.py`:** Menyediakan ringkasan statistik dan distribusi dataset.

---

### C. Lapisan Smart Contract & Blockchain (`chain/`)

#### 1. `chain/contracts/AuditTrail.sol`
* Kontrak pintar Solidity yang berjalan pada Ethereum Virtual Machine (EVM) atau jaringan Optimism Rollup (L2).
* **Fungsi Utama:**
  * `recordUpdate(roundId, clientId, hash, modelVersion)`: Mencatat komitmen hash pembaruan lokal dari klien terdaftar.
  * `recordGlobal(roundId, hash, modelVersion)`: Mencatat hash model global hasil agregasi resmi server.
  * `verifyUpdate()` & `verifyGlobal()`: Memverifikasi apakah suatu hash yang dipegang pengguna cocok dengan yang tertera di blockchain.
* **Prinsip Keamanan:**
  * Hanya alamat *gateway server* resmi yang memiliki hak menulis (`onlyGateway`).
  * Waktu pencatatan diambil dari jam blok blockchain (`block.timestamp`), sehingga server tidak dapat memalsukan waktu pencatatan.

#### 2. `chain/compile.ts`, `deploy-optimism.ts`, `benchmark-optimism.ts`
* Skrip berbasis TypeScript untuk mengompilasi kontrak Solidity menjadi *bytecode* dan *ABI*, mendeploy kontrak ke testnet Optimism Sepolia, serta mengukur konsumsi gas dan waktu konfirmasi transaksi per ronde federasi.

---

### D. Skrip Eksperimen & Analisis Skripsi (`scripts/`)

* **`scripts/run_all.py`:** Menjalankan pengujian multi-seed (seed 0, 1, 2) untuk memastikan temuan skripsi memiliki signifikansi statistik yang dapat direproduksi.
* **`scripts/make_tables.py`:** Membaca berkas hasil JSON di folder `results_dp_tuned/` dan otomatis menyusun tabel hasil format Markdown/LaTeX untuk langsung disalin ke Bab 4 naskah skripsi.
* **`scripts/pima_external_eval.py`:** Mengunduh dan menguji model hasil pelatihan ke dataset eksternal *Pima Indians Diabetes Dataset* untuk menguji daya tahan generalisasi model pada populasi asing.
* **`scripts/duplicate_leakage_check.py`:** Memverifikasi ketiadaan duplikasi data antara set latih dan set uji untuk menjamin keaslian metrik evaluasi.
* **`scripts/simulate_clients.py`:** Menjalankan 10 proses klien virtual independen yang berinteraksi secara nyata melalui HTTP REST API ke server backend untuk menguji ketahanan protokol jaringan.

---

## 4. Alur Kerja Praktis (End-to-End Walkthrough)

### Skenario A: Siklus Pelatihan Federated Learning & Blockchain
1. **Inisialisasi:** Server membaca data `data/diabetes_prediction_dataset.csv`, melakukan prapemrosesan batas klinis di `flsys/data.py`, dan menyiapkan parameter model awal $w_0$ di `flsys/model.py`.
2. **Distribusi Model:** Gawai mobile memanggil `GET /fl/global-model` untuk mengunduh bobot global $w_t$.
3. **Pelatihan Lokal:** Klien melatih model pada data lokalnya selama 2 epoch menggunakan fungsi `client_update` di `flsys/fedlearn.py`.
4. **Pertahanan Privasi:** Klien memotong norm gradien dengan batas $C$ dan menyuntikkan derau Gaussian $\sigma$ lewat `flsys/dp.py`.
5. **Serialisasi & Hashing:** Bobot diubah ke format biner `FLM1` dan dihitung nilai SHA-256 nya di `flsys/serialize.py`.
6. **Penandatanganan Digital:** Klien menandatangani hash tersebut menggunakan kunci privat Ed25519 di `flsys/identity.py`.
7. **Pengiriman ke Server:** Klien mengirimkan payload biner via `POST /fl/update`.
8. **Verifikasi & Agregasi Server:**
   * Koordinator di `app/services/fl_service.py` memverifikasi keaslian pengirim dan keutuhan hash.
   * Hash dicatat ke *smart contract* `AuditTrail.sol` melalui `flsys/ledger.py`.
   * Setelah mencapai batas minimal klien, server menggabungkan seluruh update menggunakan algoritma FedAvg/FedProx di `flsys/aggregation.py`.
   * Model global baru $w_{t+1}$ terbentuk dan hash barunya dicatat kembali ke blockchain.

---

### Skenario B: Proses Prediksi Pasien (Inference & Explainability)
1. **Pengisian Form:** Pengguna membuka aplikasi mobile FedCaretex dan mengisi 8 data kesehatan pada form.
2. **Pemanggilan API:** Aplikasi mengirimkan data JSON ke endpoint `POST /api/v1/predict` di `app/routers/predict.py`.
3. **Prapemrosesan Normalisasi:** `app/services/predict_service.py` menormalisasi nilai input sesuai tabel batas klinis (usia 0-100, glukosa 80-300, dsb.) dan mengubah teks menjadi 15 kolom numerik.
4. **Kalkulasi Probabilitas:** Model global mengevaluasi data dan menghasilkan probabilitas risiko (misal: $p = 0.68$).
5. **Penentuan Kategori:** Berdasarkan hasil kalibrasi validasi di `flsys/thresholds.py`, nilai 0.68 masuk ke dalam kategori **"Tinggi"**.
6. **Kalkulasi Transparansi SHAP:** `flsys/shap_exact.py` menjalankan 256 kombinasi koalisi untuk mengetahui parameter apa yang paling memicu skor tinggi tersebut:
   * Misal: `HbA1c_level` menyumbang $+0.18$, `blood_glucose_level` menyumbang $+0.12$.
7. **Pemberian Saran Medis:** Sistem mengambil rekomendasi kesehatan yang relevan dengan parameter dominan tersebut (misal: saran diet dan rujukan ke dokter spesialis).
8. **Penyimpanan Riwayat:** Data hasil skrining dicatat ke database SQLite melalui `app/store.py` agar pasien dapat memantau perkembangan risikonya dari waktu ke waktu.

---

## 5. Ringkasan Parameter Klinis dan Batasan Sistem

| Fitur Asli | Tipe Data | Batas Klinis Min | Batas Klinis Max | Peran Klinis |
| :--- | :--- | :---: | :---: | :--- |
| **gender** | Kategorikal | - | - | Pengaruh faktor demografis biologis |
| **age** | Numerik | 0 tahun | 100 tahun | Peningkatan resistensi insulin seiring usia |
| **hypertension** | Biner (0/1) | 0 | 1 | Komorbiditas vaskular terkait sindrom metabolik |
| **heart_disease**| Biner (0/1) | 0 | 1 | Riwayat komplikasi makrovaskular kardiovaskular |
| **smoking_history**| Kategorikal | - | - | Faktor risiko stres oksidatif & inflamasi kronis |
| **bmi** | Numerik | 10.0 $\text{kg/m}^2$ | 100.0 $\text{kg/m}^2$ | Indikator akumulasi lemak visceral & obesitas |
| **HbA1c_level** | Numerik | 3.5% | 9.0% | **Prediktor Utama:** Rata-rata glukosa darah 3 bulan |
| **blood_glucose**| Numerik | 80.0 mg/dL | 300.0 mg/dL | **Prediktor Utama:** Kadar glukosa darah sewaktu |

> [!IMPORTANT]
> **Catatan Medis & Batasan Tanggung Jawab (Disclaimer):**
> Sistem ini diposisikan murni sebagai purwarupa instrumen **skrining dini mandiri (*early screening tool*)**, bukan sebagai instrumen diagnosis klinis definitif. Keputusan medis tetap merupakan wewenang tenaga kesehatan profesional berdasarkan uji laboratorium standar.

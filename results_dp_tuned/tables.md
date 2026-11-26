**Tabel 3. Kinerja pada set uji (rerata ± SD)**

| Skenario | Accuracy | Precision | Recall | FN (dari 1275 positif) | F1 | AUC |
|---|---|---|---|---|---|---|
| E1 Terpusat | 0,9029 ± 0,0200 | 0,4696 ± 0,0598 | 0,9007 ± 0,0357 | 126,7 ± 45,6 | 0,6147 ± 0,0416 | 0,9755 ± 0,0021 |
| E2 FedAvg IID | 0,8790 ± 0,0222 | 0,4082 ± 0,0487 | 0,8892 ± 0,0193 | 141,3 ± 24,6 | 0,5580 ± 0,0413 | 0,9628 ± 0,0036 |
| E3 FedAvg Non-IID | 0,9276 ± 0,0344 | 0,6258 ± 0,2309 | 0,7556 ± 0,1219 | 311,7 ± 155,5 | 0,6536 ± 0,0770 | 0,9621 ± 0,0034 |
| E4 FedProx Non-IID | 0,9274 ± 0,0351 | 0,6270 ± 0,2314 | 0,7529 ± 0,1260 | 315,0 ± 160,6 | 0,6525 ± 0,0763 | 0,9620 ± 0,0036 |

**Tabel 4. Kinerja E5 dan E6 pada set uji (rerata ± SD)**

| Skenario | ε (δ = 10^-5) | C terpilih (per seed) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|
| E4 (tanpa DP) | tak terhingga | tidak ada | 0,9274 ± 0,0351 | 0,6270 ± 0,2314 | 0,7529 ± 0,1260 | 0,6525 ± 0,0763 | 0,9620 ± 0,0036 |
| E5 σ = 0,5 | 112,8 | 0,25; 0,25; 0,25 | 0,9147 ± 0,0697 | 0,6578 ± 0,2907 | 0,7135 ± 0,1831 | 0,6266 ± 0,1218 | 0,9578 ± 0,0033 |
| E5 σ = 1,0 | 41,3 | 0,1; 0,25; 0,1 | 0,8968 ± 0,0678 | 0,7019 ± 0,3553 | 0,5020 ± 0,4251 | 0,4047 ± 0,2829 | 0,9363 ± 0,0086 |
| E5 σ = 2,0 | 16,9 | 0,1; 0,1; 0,1 | 0,6948 ± 0,2679 | 0,4420 ± 0,4852 | 0,5239 ± 0,4712 | 0,1860 ± 0,1364 | 0,7584 ± 0,0684 |
| E6 terintegrasi (σ = 1,0) | 41,3 | 0,1; 0,25; 0,1 | 0,8968 ± 0,0678 | 0,7019 ± 0,3553 | 0,5020 ± 0,4251 | 0,4047 ± 0,2829 | 0,9363 ± 0,0086 |

**Tabel 5. AUC validasi menurut clip norm C (rerata; tebal = terpilih)**

| σ | ε | C = 0,1 | C = 0,25 | C = 0,5 | C = 1,0 |
|---|---|---|---|---|---|
| 0,5 | 112,8 | 0,949 | **0,957** | 0,948 | 0,897 |
| 1,0 | 41,3 | **0,930** | 0,917 | 0,762 | 0,634 |
| 2,0 | 16,9 | **0,756** | 0,542 | 0,469 | 0,471 |

**Tabel 7. Overhead per ronde (rerata, 10 klien)**

| Ukuran | Nilai |
|---|---|
| Ukuran payload per klien | 4.236 byte |
| Waktu hash per klien | 0,13 ms |
| Waktu pencatatan ledger per klien | 69,0 ms |
| Gas per ronde | 1.060.180 |
| Waktu pelatihan per ronde | 0,26 s |

**Tabel 8, Rerata |SHAP| per fitur** (galat efisiensi maks E6 = 1,4e-07; 6,3 ms/sampel)

| Fitur | E4 (tanpa DP) | E6 (DP) |
|---|---|---|
| HbA1c_level | 0,103 | 0,072 |
| blood_glucose_level | 0,084 | 0,072 |
| age | 0,055 | 0,027 |
| gender | 0,032 | 0,034 |
| bmi | 0,027 | 0,008 |
| smoking_history | 0,025 | 0,020 |
| hypertension | 0,010 | 0,004 |
| heart_disease | 0,005 | 0,011 |

**Tabel 6. Kurva privasi–utilitas dan kalibrasi ambang (set uji, rerata)**

| Skenario | ε | C terpilih | AUC | Ambang F1: precision / recall | Ambang recall validasi ≥ 0,90: precision / recall |
|---|---|---|---|---|---|
| E4 (tanpa DP) | tak terhingga | tidak ada | 0,9620 ± 0,0036 | 0,815 / 0,647 | 0,386 / 0,899 |
| E5 σ = 0,25 | 345,6 | 0,25; 0,25; 0,25 | 0,9607 ± 0,0034 | 0,806 / 0,649 | 0,375 / 0,907 |
| E5 σ = 0,5 | 112,8 | 0,25; 0,25; 0,25 | 0,9578 ± 0,0033 | 0,834 / 0,630 | 0,353 / 0,906 |
| E5 σ = 0,75 | 61,8 | 0,25; 0,25; 0,25 | 0,9490 ± 0,0038 | 0,790 / 0,616 | 0,312 / 0,907 |
| E5 σ = 1,0 | 41,3 | 0,1; 0,25; 0,1 | 0,9363 ± 0,0086 | 0,690 / 0,614 | 0,259 / 0,917 |
| E5 σ = 1,5 | 24,2 | 0,1; 0,1; 0,1 | 0,8776 ± 0,0312 | 0,544 / 0,518 | 0,166 / 0,926 |
| E5 σ = 2,0 | 16,9 | 0,1; 0,1; 0,1 | 0,7584 ± 0,0684 | 0,280 / 0,409 | 0,127 / 0,873 |

**Tabel 9. Kinerja eksternal pada Pima** (752 dari 768 baris, prevalensi 35,1%)

| Skenario | AUC internal | AUC Pima | Recall @ ambang 0,5 | Recall @ ambang validasi |
|---|---|---|---|---|
| Glukosa saja (acuan, tanpa model) | tidak ada | 0,7921 | tidak ada | tidak ada |
| E1 Terpusat | 0,9755 | 0,7678 ± 0,0101 | 0,059 | 0,045 |
| E2 FedAvg IID | 0,9628 | 0,8263 ± 0,0008 | 0,037 | 0,034 |
| E3 FedAvg Non-IID | 0,9621 | 0,8247 ± 0,0024 | 0,014 | 0,064 |
| E4 FedProx Non-IID | 0,9620 | 0,8254 ± 0,0022 | 0,014 | 0,066 |
| E5 σ = 0,5 | 0,9578 | 0,8222 ± 0,0040 | 0,072 | 0,093 |
| E5 σ = 1,0 (sama dengan E6) | 0,9363 | 0,7876 ± 0,0379 | 0,106 | 0,198 |
| E5 σ = 2,0 | 0,7584 | 0,7548 ± 0,0637 | 0,341 | 0,952 |

**Pemeriksaan duplikat (model E4)**

| Seed | Baris uji identik dengan baris latih | AUC semua baris | AUC tanpa baris identik |
|---|---|---|---|
| 0 | 784 dari 15000 | 0,9661 | 0,9662 |
| 1 | 821 dari 15000 | 0,9590 | 0,9595 |
| 2 | 830 dari 15000 | 0,9610 | 0,9618 |

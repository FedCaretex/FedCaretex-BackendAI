# Kontrak API untuk aplikasi mobile (FedCaretex-Mobile)

Basis URL: `http://<host>:8000` (Swagger interaktif di `/docs`). Semua badan permintaan/respons JSON.
Mode `dev` (bawaan) dan `prod` dijelaskan di `README.md` bagian 5.1.

## Autentikasi pengguna

| Endpoint | Badan | Respons |
|---|---|---|
| `POST /auth/register` | `{name, email, password}` | `{access_token, token_type, user_id, name, email}` |
| `POST /auth/login` | `{email, password}` | sama |
| `GET /auth/me` | header `Authorization: Bearer <token>` | `{user_id, name, email}` |
| `POST /auth/logout` | header Bearer | `{revoked: true}` |

- Simpan `access_token` di penyimpanan aman (Keystore/Keychain), kirim sebagai `Authorization: Bearer <token>`.
- Token kedaluwarsa (`TOKEN_TTL_HOURS`, bawaan 168 jam) memberi `401`: arahkan ke layar masuk.
- `429` (rate limit): baca header `Retry-After` (detik).
- Akun demo (hanya `dev`): `demo@fedcaretex.ai` / `demo123`.

## Model global dan ambang risiko

`GET /fl/global-model` (tanpa autentikasi) memberi semua yang dibutuhkan inferensi di perangkat:

```json
{
  "round_id": 4, "model_version": 3,
  "hash": "3d1235...b6bd", "ledger_verified": true,
  "params_b64": "RkxNMSEE...", "n_params": 1057, "layers": [15, 32, 16, 1],
  "training": {"algo": "fedavg", "prox_mu": 0.0, "local_epochs": 2, "lr": 0.05, "batch_size": 64},
  "dp": {"enabled": true, "clip_norm": 0.1, "noise_multiplier": 1.0, "delta": 1e-05,
         "accountant": "RDP Gaussian, sensitivitas=C, tanpa amplifikasi subsampling",
         "epsilon_per_round": 5.2985},
  "shap_baseline": [0.4237, 0.1923, "... (15 nilai)"],
  "data_source": "csv",
  "risk_thresholds": {"source": "validation", "low": 0.31, "high": 0.55, "target_recall": 0.9,
                      "rule": "Rendah: p < low; Sedang: low <= p < high; Tinggi: p >= high"}
}
```

Aturan aplikasi (wajib):
1. Hitung `SHA-256(base64decode(params_b64))` dan bandingkan dengan `hash`; tolak model bila beda.
2. Tolak model bila `ledger_verified` bernilai `false`, atau cocokkan sendiri lewat `GET /audit/verify?round_id=<model_version>&hash=<hash>`.
3. Kategori risiko di perangkat memakai `risk_thresholds.low/high` dari respons ini, **bukan** konstanta di aplikasi, agar sama dengan server.
4. Ambang dikalibrasi di data validasi server dan tidak berpindah antarpopulasi (naskah Bagian 3.7).

`GET /fl/thresholds` memberi rincian kalibrasi: `threshold_f1`, `threshold_recall`, `at_f1`/`at_recall`
(precision dan recall pada tiap batas), `prevalence_val`, dan `degenerate` (true bila kategori Sedang kosong
karena model terlalu lemah).

## Prediksi di server (pembanding mode perangkat)

`POST /predict` (header Bearer; di `prod` wajib) dengan badan 8 fitur:

```json
{"gender": "Male", "age": 55, "hypertension": 1, "heart_disease": 0,
 "smoking_history": "former", "bmi": 31.5, "HbA1c_level": 7.0, "blood_glucose_level": 180}
```

Nilai valid: `gender` ∈ Female/Male/Other; `smoking_history` ∈ No Info/never/former/current/not current/ever;
`age` 0–120; `bmi` 10–100; `HbA1c_level` 3–20; `blood_glucose_level` 40–500 (di luar itu `422`).
Respons: `probability`, `risk_score` (0–100), `category`, `message`, `base_value`,
`shap_values` (peta fitur → kontribusi), `shap_breakdown` (urut menurut |kontribusi|), `recommendations`,
`model_version`, `model_hash`, `data_source`. Properti: `sum(shap_values) = probability − base_value`.

`GET /history/{user_id}` → daftar `{id, user_id, timestamp, category, risk_score, probability, top_feature, model_version}`.
Di `prod` hanya pemilik token yang boleh membaca riwayatnya sendiri (`403` bila beda).

## Federated learning dari perangkat

Urutan: `POST /fl/register-client` → `GET /fl/global-model` (verifikasi hash) → latih lokal → DP
(clip `dp.clip_norm`, noise `dp.noise_multiplier × dp.clip_norm`) → serialisasi FLM1 → `POST /fl/submit-update`.
Format badan dan kode penolakan: `README.md` bagian 6. Setiap penolakan berbentuk
`{"detail": {"code": "...", "message": "..."}}`.

| Kode | HTTP | Arti | Tindakan aplikasi |
|---|---|---|---|
| `unregistered_client` | 403 | kunci belum didaftarkan | panggil `/fl/register-client` |
| `stale_round` | 409 | ronde sudah berganti | ambil model global lagi |
| `duplicate_update` | 409 | sudah mengirim di ronde ini | tunggu ronde berikutnya |
| `integrity_failed` / `bad_payload` | 422 | hash/tanda tangan/ukuran salah | periksa serialisasi (uji vektor emas) |
| `ledger_rejected` | 409 | ledger menolak | coba lagi di ronde berikutnya |

`POST /fl/aggregate` hanya untuk Peneliti/demo. Di `prod` wajib header `X-Admin-Token`; **jangan menanam
token admin di aplikasi pengguna**.

## Audit

`GET /audit/{round_id}` dan `GET /audit/verify?round_id=&hash=[&client_id=]` (lihat README bagian 6).

## Catatan untuk pengembang frontend

- `GET /dataset/random` hanya demo dan nonaktif di `prod`.
- Pada `dev`, server dapat berjalan di atas data sintetis (`data_source: "synthetic"`) bila `DATASET_CSV` kosong.
  Tampilkan `data_source` di layar pengaturan agar tidak salah mengira model sudah dilatih pada data asli.
- Hasil prediksi adalah skrining berbasis model, bukan diagnosis; tampilkan `recommendations` terakhir (disclaimer).

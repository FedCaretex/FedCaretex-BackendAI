"""
===================================================================================
LAYANAN INFERENSI PREDIKSI, KALKULASI SHAP, & REKOMENDASI MEDIS
(app/services/predict_service.py)
===================================================================================
Modul ini menghubungkan permintaan prediksi pengguna dengan model AI global terbaru
dari koordinator Federated Learning.

ALUR KERJA SERVICE PREDIKSI:
1. Snapshot Model: Mengambil bobot model global aktif (w), nomor versi, dan hash SHA-256.
2. Prapemrosesan Normalisasi: Memetakan 8 data input pasien menjadi matriks 15 kolom
   menggunakan batas klinis baku pada flsys/data.py.
3. Feed-Forward Inferensi: Menghitung probabilitas risiko diabetes p in [0.0, 1.0].
4. Explainable AI (SHAP): Menghitung nilai Shapley eksak 256 koalisi fitur terhadap
   baseline populasi (flsys/shap_exact.py).
5. Kategorisasi Risiko: Mengelompokkan p ke dalam kategori: Rendah, Sedang, atau Tinggi
   berdasarkan ambang batas validasi (Recall >= 90% dan F1-max).
6. Personalisasi Rekomendasi: Memilih 3 faktor pemicu risiko terbesar yang menaikkan
   skor dan memetakan saran gaya hidup medis yang relevan.
===================================================================================
"""

from __future__ import annotations

import pandas as pd

from flsys import data as D
from flsys import model as M
from flsys.shap_exact import exact_shap

from .fl_service import get_coordinator

# Pemetaan nama teknis fitur ke label deskriptif dalam Bahasa Indonesia
FEATURE_LABELS_ID = {
    "gender": "Jenis kelamin",
    "age": "Usia",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit jantung",
    "smoking_history": "Riwayat merokok",
    "bmi": "Indeks massa tubuh (BMI)",
    "HbA1c_level": "Kadar HbA1c",
    "blood_glucose_level": "Kadar glukosa darah",
}

# Saran gaya hidup sehat berbasis bukti medis (hanya dimunculkan untuk fitur yang menaikkan risiko)
RECOMMENDATIONS_ID = {
    "HbA1c_level": "Periksakan ulang HbA1c di fasilitas kesehatan (ADA: 5,7-6,4% prediabetes, >=6,5% ambang diagnosis).",
    "blood_glucose_level": "Kurangi gula sederhana/minuman manis dan periksakan glukosa darah puasa.",
    "bmi": "Turunkan berat badan bertahap; targetkan aktivitas fisik sedang +/-150 menit per minggu.",
    "hypertension": "Kontrol tekanan darah secara rutin dan batasi asupan garam.",
    "heart_disease": "Lanjutkan kontrol rutin penyakit jantung dan diskusikan risiko diabetes dengan dokter.",
    "smoking_history": "Pertimbangkan berhenti merokok; merokok meningkatkan risiko komplikasi metabolik.",
    "age": "Usia tidak dapat diubah; lakukan skrining gula darah secara berkala.",
}

# Pernyataan pelepasan tanggung jawab medis resmi
DISCLAIMER = "Hasil ini skrining berbasis model, bukan diagnosis medis. Konsultasikan dengan tenaga kesehatan."


def _category(p: float, low: float, high: float) -> str:
    """Mengelompokkan probabilitas p ke dalam label Rendah, Sedang, atau Tinggi."""
    return "Rendah" if p < low else ("Sedang" if p < high else "Tinggi")


def predict(features: dict) -> dict:
    """
    Mengeksekusi inferensi lengkap atas fitur klinis masukan pasien.
    
    Parameter:
      - features: Dictionary berisi 8 fitur (gender, age, hypertension, heart_disease,
                  smoking_history, bmi, HbA1c_level, blood_glucose_level).
                  
    Mengembalikan dictionary lengkap:
      - probability: Nilai kontinu probabilitas [0.0 s.d. 1.0]
      - risk_score: Persentase risiko [0.0 s.d. 100.0%]
      - category: 'Rendah' | 'Sedang' | 'Tinggi'
      - base_value: Probabilitas dasar populasi (baseline)
      - shap_values: Dictionary kontribusi tiap fitur
      - shap_breakdown: Daftar fitur berurutan dari kontribusi terbesar
      - recommendations: Daftar saran medis yang dipersonalisasi
      - model_version & model_hash: Bukti versi model yang digunakan
    """
    # 1. Ambil koordinator FL dan snapshot model global terkini
    coord = get_coordinator()
    w, version, h = coord.model_snapshot()
    
    # 2. Prapemrosesan data klinis pasien menjadi matriks 15 kolom
    df = pd.DataFrame([features], columns=D.RAW_FEATURES)
    x = D.preprocess(df)[0]
    
    # 3. Hitung probabilitas prediksi pasien dan probabilitas baseline populasi
    p = float(M.predict_proba(w, x[None])[0])
    base_p = float(M.predict_proba(w, coord.baseline[None])[0])
    
    # 4. Hitung kontribusi atribusi SHAP eksak (256 evaluasi koalisi)
    phi = exact_shap(w, x, coord.baseline)

    # 5. Susun rincian kontribusi per fitur beserta arah pengaruhnya
    items = [
        {
            "feature": f,
            "label": FEATURE_LABELS_ID[f],
            "value": features[f],
            "contribution": float(phi[i]),
            "direction": "menaikkan" if phi[i] > 0 else "menurunkan",
        }
        for i, f in enumerate(D.RAW_FEATURES)
    ]
    # Urutkan dari dampak absolut terbesar ke terkecil
    items.sort(key=lambda it: abs(it["contribution"]), reverse=True)

    # 6. Ambil hingga 3 rekomendasi relevan untuk fitur yang menaikkan risiko
    recs = [
        RECOMMENDATIONS_ID[it["feature"]]
        for it in items[:3]
        if it["contribution"] > 0 and it["feature"] in RECOMMENDATIONS_ID
    ]
    recs.append(DISCLAIMER)

    # 7. Kembalikan struktur respons komprehensif
    return {
        "probability": p,
        "risk_score": round(p * 100, 2),
        "category": _category(p, *coord.risk_bands()),
        "base_value": base_p,  # f(baseline); properti efisiensi: sum(phi) = probability - base_value
        "shap_values": {it["feature"]: it["contribution"] for it in items},
        "shap_breakdown": items,
        "recommendations": recs,
        "model_version": version,
        "model_hash": h,
        "data_source": coord.data_source,
    }

def predict_what_if(baseline_features: dict, changes: dict) -> dict:
    """Simulasi perubahan faktor gaya hidup/klinis tanpa menyimpan ke history."""
    base_out = predict(baseline_features)
    
    scenario_features = dict(baseline_features)
    changed_summary = {}
    for k, v in changes.items():
        if k in D.RAW_FEATURES and v != baseline_features.get(k):
            changed_summary[k] = {"before": baseline_features[k], "after": v}
            scenario_features[k] = v
    
    scen_out = predict(scenario_features)
    shap_deltas = {
        f: round(scen_out["shap_values"][f] - base_out["shap_values"][f], 6)
        for f in D.RAW_FEATURES
    }
    
    return {
        "baseline_probability": base_out["probability"],
        "scenario_probability": scen_out["probability"],
        "delta_probability": round(scen_out["probability"] - base_out["probability"], 6),
        "baseline_category": base_out["category"],
        "scenario_category": scen_out["category"],
        "changed_features": changed_summary,
        "shap_deltas": shap_deltas,
        "scenario": scen_out,
    }
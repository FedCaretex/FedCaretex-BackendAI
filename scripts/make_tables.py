"""Buat Tabel 3 sampai 9 naskah (Hasil dan Pembahasan) langsung dari berkas hasil eksperimen.

Pakai:  python scripts/make_tables.py        Keluaran: results_dp_tuned/tables.md (dan dicetak)
Berkas yang dibaca (di RESULTS_DIR): summary.json, e5_extended_*.json, pima_external_*.json,
duplicate_check*.json. Bagian yang berkasnya belum ada dilewati dengan catatan.
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from _common import RESULTS, summary_path


def f(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def ms(vals, nd=4):
    v = np.asarray(vals, dtype=float)
    return f"{f(v.mean(), nd)} ± {f(v.std(ddof=1) if len(v) > 1 else 0.0, nd)}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load_list(merged, pattern):
    p = RESULTS / merged
    if p.exists():
        return json.loads(p.read_text(encoding="utf8"))
    rows = []
    for fn in sorted(glob.glob(str(RESULTS / pattern))):
        d = json.loads(Path(fn).read_text(encoding="utf8"))
        rows += d if isinstance(d, list) else [d]
    return rows


def tabel3_4_5_7_8(S, runs):
    out = []
    names = {"E1": "E1 Terpusat", "E2": "E2 FedAvg IID", "E3": "E3 FedAvg Non-IID", "E4": "E4 FedProx Non-IID"}
    rows = []
    for e, name in names.items():
        m = S[e]
        fn = [r[e]["fn"] for r in runs]
        rows.append([name] + [f"{f(m[k]['mean'])} ± {f(m[k]['sd'])}" for k in ("accuracy", "precision", "recall")]
                    + [ms(fn, 1)] + [f"{f(m[k]['mean'])} ± {f(m[k]['sd'])}" for k in ("f1", "auc")])
    out.append("**Tabel 3. Kinerja pada set uji (rerata ± SD)**\n\n" + table(
        ["Skenario", "Accuracy", "Precision", "Recall", f"FN (dari {runs[0]['E1']['tp'] + runs[0]['E1']['fn']} positif)", "F1", "AUC"], rows))

    def line(name, eps, c, m):
        return [name, eps, c] + [f"{f(m[k]['mean'])} ± {f(m[k]['sd'])}" for k in ("accuracy", "precision", "recall", "f1", "auc")]
    rows = [line("E4 (tanpa DP)", "tak terhingga", "tidak ada", S["E4"])]
    for sg, m in S["E5"].items():
        rows.append(line(f"E5 σ = {f(float(sg), 1)}", f(m["epsilon_rdp"], 1),
                         "; ".join(f(c, 2).rstrip("0").rstrip(",") if c != 0.1 else "0,1" for c in m["clip_chosen_per_seed"]), m))
    e6 = S["E6"]
    sg6 = str(runs[0]["E6"].get("sigma", "1.0"))
    rows.append(line(f"E6 terintegrasi (σ = {f(float(sg6), 1)})", f(S["E5"][sg6]["epsilon_rdp"], 1) if sg6 in S["E5"] else "",
                     "; ".join(str(c).replace(".", ",") for c in e6["clip_chosen_per_seed"]), e6))
    out.append("**Tabel 4. Kinerja E5 dan E6 pada set uji (rerata ± SD)**\n\n" + table(
        ["Skenario", "ε (δ = 10^-5)", "C terpilih (per seed)", "Accuracy", "Precision", "Recall", "F1", "AUC"], rows))

    cs = sorted({float(c) for r in runs for v in r["E5"].values() for c in v["clip_val_auc"]})
    rows = []
    for sg, m in S["E5"].items():
        means = {c: np.mean([r["E5"][sg]["clip_val_auc"][str(c)] for r in runs]) for c in cs}
        best = max(means, key=means.get)
        rows.append([f(float(sg), 1), f(m["epsilon_rdp"], 1)] + [
            ("**" + f(means[c], 3) + "**") if c == best else f(means[c], 3) for c in cs])
    out.append("**Tabel 5. AUC validasi menurut clip norm C (rerata; tebal = terpilih)**\n\n" + table(
        ["σ", "ε"] + [f"C = {str(c).replace('.', ',')}" for c in cs], rows))

    o = S["E6"]["overhead_mean"]
    out.append("**Tabel 7. Overhead per ronde (rerata, 10 klien)**\n\n" + table(["Ukuran", "Nilai"], [
        ["Ukuran payload per klien", f"{o['payload_bytes_per_client']:,.0f} byte".replace(",", ".")],
        ["Waktu hash per klien", f"{f(o['t_hash_ms_per_client'], 2)} ms"],
        ["Waktu pencatatan ledger per klien", f"{f(o['t_ledger_ms_per_client'], 1)} ms"],
        ["Gas per ronde", f"{o['gas_per_round']:,.0f}".replace(",", ".")],
        ["Waktu pelatihan per ronde", f"{f(o['t_train_s_per_round'], 2)} s"]]))

    p4, p6 = S["E4"]["mean_abs_phi"], S["E6"]["mean_abs_phi"]
    rows = [[k, f(p4[k], 3), f(p6[k], 3)] for k in sorted(p4, key=p4.get, reverse=True)]
    err = f"{S['E6']['shap_max_eff_err']:.1e}".replace(".", ",")
    out.append(f"**Tabel 8. Rerata |SHAP| per fitur** (galat efisiensi maks E6 = {err}; "
               f"{f(S['E6']['shap_ms_per_sample'], 1)} ms/sampel)\n\n" + table(["Fitur", "E4 (tanpa DP)", "E6 (DP)"], rows))
    return out


def tabel6(ext):
    by = defaultdict(list)
    for r in ext:
        by[(r["seed"], r["tag"], r["sigma"])].append(r)
    seeds = sorted({r["seed"] for r in ext})
    rows = []
    e4 = [r for r in ext if r["tag"] == "E4"]
    if e4:
        rows.append(["E4 (tanpa DP)", "tak terhingga", "tidak ada", ms([r["test_auc"] for r in e4]),
                     f"{f(np.mean([r['calib']['f1']['test_prec'] for r in e4]), 3)} / {f(np.mean([r['calib']['f1']['test_rec'] for r in e4]), 3)}",
                     f"{f(np.mean([r['calib']['rec90']['test_prec'] for r in e4]), 3)} / {f(np.mean([r['calib']['rec90']['test_rec'] for r in e4]), 3)}"])
    for sg in sorted({r["sigma"] for r in ext if r["tag"] == "E5"}):
        ch = [max(by[(s, "E5", sg)], key=lambda r: r["val_auc"]) for s in seeds if (s, "E5", sg) in by]
        rows.append([f"E5 σ = {f(sg, 2).rstrip('0').rstrip(',') if sg not in (1.0, 2.0) else f(sg, 1)}", f(ch[0]["eps"], 1),
                     "; ".join(str(c["C"]).replace(".", ",") for c in ch), ms([c["test_auc"] for c in ch]),
                     f"{f(np.mean([c['calib']['f1']['test_prec'] for c in ch]), 3)} / {f(np.mean([c['calib']['f1']['test_rec'] for c in ch]), 3)}",
                     f"{f(np.mean([c['calib']['rec90']['test_prec'] for c in ch]), 3)} / {f(np.mean([c['calib']['rec90']['test_rec'] for c in ch]), 3)}"])
    return "**Tabel 6. Kurva privasi–utilitas dan kalibrasi ambang (set uji, rerata)**\n\n" + table(
        ["Skenario", "ε", "C terpilih", "AUC", "Ambang F1: precision / recall", "Ambang recall validasi ≥ 0,90: precision / recall"], rows)


def tabel9(pima):
    names = {"E1": "E1 Terpusat", "E2": "E2 FedAvg IID", "E3": "E3 FedAvg Non-IID", "E4": "E4 FedProx Non-IID",
             "E5_0.5": "E5 σ = 0,5", "E5_1.0": "E5 σ = 1,0 (sama dengan E6)", "E5_2.0": "E5 σ = 2,0"}
    rows = [["Glukosa saja (acuan, tanpa model)", "tidak ada", f(np.mean([p["glucose_only_auc"] for p in pima]), 4), "tidak ada", "tidak ada"]]
    for k, name in names.items():
        rs = [p["res"][k] for p in pima if k in p["res"]]
        if rs:
            rows.append([name, f(np.mean([r["int_auc"] for r in rs]), 4), ms([r["pima_auc"] for r in rs]),
                         f(np.mean([r["at05"]["rec"] for r in rs]), 3), f(np.mean([r["at_thr90"]["rec"] for r in rs]), 3)])
    p0 = pima[0]
    return (f"**Tabel 9. Kinerja eksternal pada Pima** ({p0['n_used']} dari {p0['n_all']} baris, prevalensi {f(p0['prev'] * 100, 1)}%)\n\n"
            + table(["Skenario", "AUC internal", "AUC Pima", "Recall @ ambang 0,5", "Recall @ ambang validasi"], rows))


def tabel_dup(dup):
    rows = [[d["seed"], f"{d['n_dup_in_train']} dari {d['n_test']}", f(d["auc_all"], 4), f(d["auc_nodup"], 4)] for d in dup]
    return "**Pemeriksaan duplikat (model E4)**\n\n" + table(
        ["Seed", "Baris uji identik dengan baris latih", "AUC semua baris", "AUC tanpa baris identik"], rows)


def build() -> str:
    parts, sp = [], summary_path()
    if sp:
        n = json.loads(sp.read_text(encoding="utf8"))
        parts += tabel3_4_5_7_8(n["summary"], n["runs"])
    else:
        parts.append("_summary.json tidak ditemukan: jalankan run_experiments.py_")
    ext = load_list("e5_extended_all_runs.json", "e5_extended_seed*.json")
    parts.append(tabel6(ext) if ext else "_Tabel 6 dilewati: jalankan scripts/e5_extended_sweep.py_")
    pima = load_list("pima_external_all_seeds.json", "pima_external_seed*.json")
    parts.append(tabel9(pima) if pima else "_Tabel 9 dilewati: jalankan scripts/pima_external_eval.py_")
    dup = load_list("duplicate_check.json", "duplicate_check_seed*.json")
    parts.append(tabel_dup(dup) if dup else "_Pemeriksaan duplikat dilewati: jalankan scripts/duplicate_leakage_check.py_")
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    text = build()
    (RESULTS / "tables.md").write_text(text, encoding="utf8")
    print(text)

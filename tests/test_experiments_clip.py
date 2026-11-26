"""Pemilihan clip norm C pada E5 harus memakai validasi, dan E6 harus memakai C terpilih."""

import json

from flsys.experiments import main


def test_e5_clip_selected_from_grid_and_e6_uses_it(tmp_path):
    main(
        [
            "--seeds", "0", "--rounds", "2", "--clients", "4",
            "--sigma-grid", "0.5", "1.0", "--clip-grid", "0.1", "0.5",
            "--shap-samples", "2", "--n-synth", "3000", "--out", str(tmp_path),
        ]
    )  # fmt: skip
    out = json.loads((tmp_path / "SYNTHETIC_summary.json").read_text())
    run = out["runs"][0]
    for sg, v in run["E5"].items():
        assert v["clip_chosen"] in (0.1, 0.5)
        assert set(v["clip_val_auc"]) == {"0.1", "0.5"}
        best = max(v["clip_val_auc"], key=v["clip_val_auc"].get)
        assert float(best) == v["clip_chosen"]  # dipilih di VALIDASI
    assert run["E6"]["clip_chosen"] == run["E5"]["1.0"]["clip_chosen"]
    assert run["E6"]["same_model_as_without_ledger"] is True
    assert "mean_abs_phi" in run["E4_shap"]

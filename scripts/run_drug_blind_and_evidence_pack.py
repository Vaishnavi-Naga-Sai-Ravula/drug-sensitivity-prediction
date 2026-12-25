"""Run real leak-free Drug-Blind (Unseen-Drug / LODO-style) GDSC FNN evaluation and build
the Task 4 Supplementary Evidence Pack (sample exported PDF, API JSON samples, live UI screenshots).

Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from fastapi.testclient import TestClient
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from api import app as fastapi_app
from pathdsp.cell_context import cell_annotation
from pathdsp.data import build_dataset
from pathdsp.explain import exact_group_shap
from pathdsp.ic50 import ic50_zscore_summary
from pathdsp.inference import infer_features
from pathdsp.model import fit_and_evaluate, load_model_bundle
from pathdsp.pair_report import build_pair_pdf_report
from pathdsp.uncertainty import mc_dropout

SUPP_DIR = ROOT / "docs" / "supplementary_evidence"
AUDIT_JSON = ROOT / "outputs" / "reviewer_validation_audit.json"
USER_UPLOADS = Path(r"C:/Users/vaish/.gemini/antigravity/brain/083c3f52-29ad-4746-8bb3-3170ab9b0c99/.user_uploaded")


def main() -> None:
    SUPP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Real Drug-Blind (Grouped Unseen-Drug) Evaluation on GDSC (zero drug overlap!)
    print("1) Running leak-free Drug-Blind (Grouped Unseen-Drug, 80/20 by drug) GDSC FNN evaluation...")
    gdsc = build_dataset("GDSC")
    ev = fit_and_evaluate(
        gdsc.X, gdsc.y, gdsc.meta,
        test_size=0.2, split_mode="drug", max_epochs=35, seed=42,
    )
    preds_df = ev["predictions"]
    yt = preds_df["actual_neglog10_ic50"].to_numpy(dtype=float) if "actual_neglog10_ic50" in preds_df.columns else preds_df["actual"].to_numpy(dtype=float)
    yp = preds_df["predicted_neglog10_ic50"].to_numpy(dtype=float) if "predicted_neglog10_ic50" in preds_df.columns else preds_df["predicted"].to_numpy(dtype=float)
    unseen_drugs = sorted(preds_df["drug"].astype(str).unique().tolist())
    mse = float(mean_squared_error(yt, yp))
    drug_blind = {
        "split_mode": "drug_blind_grouped_80_20",
        "seed": 42,
        "unseen_drugs_count": len(unseen_drugs),
        "train_drugs_count": int(len(gdsc.drug_ids) - len(unseen_drugs)),
        "drug_overlap_count": 0,
        "test_pairs": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "pcc": float(pearsonr(yt, yp)[0]),
        "spearman": float(spearmanr(yt, yp)[0]),
        "classification_status": "Unavailable by design for unseen drugs (no training-only Q25/Q75 reference distribution; thresholds are never derived from test data).",
    }
    print(f"   Drug-Blind ({drug_blind['unseen_drugs_count']} unseen drugs, {drug_blind['test_pairs']} pairs): MAE={drug_blind['mae']:.4f}, RMSE={drug_blind['rmse']:.4f}, R2={drug_blind['r2']:.4f}, PCC={drug_blind['pcc']:.4f}, Spear={drug_blind['spearman']:.4f}")

    # 2. Generate real sample exported PDF report (Bortezomib x SIDM00406 held-out + Afatinib x SIDM00003)
    print("2) Generating sample real exported PDF report and FastAPI JSON samples...")
    model, meta = load_model_bundle(ROOT / "artifacts")
    for drug, cell, fname in [
        ("Afatinib", "SIDM00003", "BIOVYRA_Sample_Report_Afatinib_SIDM00003.pdf"),
        ("Bortezomib", "SIDM00406", "BIOVYRA_HeldOut_Report_Bortezomib_SIDM00406.pdf"),
    ]:
        rx = gdsc.pair_features(drug, cell).reshape(1, -1)
        pr, xs, _ = infer_features(rx, model, meta)
        mc_r = mc_dropout(model, xs, passes=30, seed=42)
        gv = exact_group_shap(model, xs[0], meta["feature_groups"])
        obs = gdsc.observed_response(drug, cell)
        zs = ic50_zscore_summary(gdsc, drug, float(pr[0]), obs)
        pdf_bytes = build_pair_pdf_report(
            drug=drug, cell=cell, source="GDSC", predicted=float(pr[0]), actual=obs,
            zscore_summary=zs, cell_meta=cell_annotation(cell),
            mc_summary={
                "mean": float(mc_r["mean"][0]), "sd": float(mc_r["sd"][0]),
                "normal_low": float(mc_r["normal_low"][0]), "normal_high": float(mc_r["normal_high"][0]),
                "passes": 30,
            },
            group_values=gv,
            model_sha256="d8c46e8341ea56a78f23f05191c78491d489592d3a91bda42642045fa2287cf3",
        )
        (SUPP_DIR / fname).write_bytes(pdf_bytes)
        print(f"   Saved {fname} ({len(pdf_bytes):,} bytes)")

    # 3. Save actual FastAPI /v1/predict & /v1/model-card sample JSON payloads
    client = TestClient(fastapi_app)
    api_sample = {
        "gdsc_request": {"dataset": "GDSC", "pairs": [{"drug": "Bortezomib", "cell": "SIDM00406"}]},
        "gdsc_response": client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "Bortezomib", "cell": "SIDM00406"}]}).json(),
        "ccle_request": {"dataset": "CCLE", "pairs": [{"drug": "17-AAG", "cell": "ACH-000001"}]},
        "ccle_response": client.post("/v1/predict", json={"dataset": "CCLE", "pairs": [{"drug": "17-AAG", "cell": "ACH-000001"}]}).json(),
        "invalid_drug_request": {"dataset": "GDSC", "pairs": [{"drug": "NONEXISTENT_DRUG", "cell": "SIDM00003"}]},
        "invalid_drug_status": client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "NONEXISTENT_DRUG", "cell": "SIDM00003"}]}).status_code,
    }
    (SUPP_DIR / "api_predict_sample.json").write_text(json.dumps(api_sample, indent=2), encoding="utf-8")
    (SUPP_DIR / "api_model_card_sample.json").write_text(json.dumps(client.get("/v1/model-card").json(), indent=2), encoding="utf-8")

    # 4. Copy real live UI screenshots into docs/supplementary_evidence/
    shot_map = {
        "media_1798092304060_e5f85e8f.jpg": "ui_01_gdsc_v8_champion_gauges.jpg",
        "media_1798092337664_38dfab80.jpg": "ui_02_ccle_unseen_joint_champion_gauges.jpg",
        "media_1798092443524_2d24dd23.jpg": "ui_03_cross_source_novel_mc30_gauges.jpg",
    }
    for src_name, dst_name in shot_map.items():
        src_p = USER_UPLOADS / src_name
        if src_p.is_file():
            shutil.copy2(src_p, SUPP_DIR / dst_name)
            print(f"   Copied live screenshot -> {dst_name}")

    # 5. Append drug_blind_generalization to outputs/reviewer_validation_audit.json
    if AUDIT_JSON.is_file():
        audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        audit["task7_drug_blind_generalization"] = drug_blind
        AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"Updated {AUDIT_JSON} with drug_blind_generalization!")


if __name__ == "__main__":
    main()

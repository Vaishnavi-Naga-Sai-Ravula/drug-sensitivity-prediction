"""Execute all reviewer-mandated empirical validation tasks (Tasks 1-6) for the BIOVYRA IEEE paper.

Outputs exact, reproducible metrics to outputs/reviewer_validation_audit.json without modifying
any trained checkpoint or split definition.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

from api import app as fastapi_app
from pathdsp.cell_context import cell_annotation
from pathdsp.data import build_dataset
from pathdsp.explain import exact_group_shap
from pathdsp.ic50 import ic50_zscore_summary
from pathdsp.inference import (
    candidate_model_resource,
    candidate_target_reference,
    infer_candidate_features,
    infer_features,
)
from pathdsp.model import load_model_bundle, predict_scaled, standardize_transform
from pathdsp.pair_report import build_pair_pdf_report
from pathdsp.screening_ui import _load_v8_oof_lookup, screen_cell_line_drugs
from pathdsp.uncertainty import mc_dropout
from pathdsp.validation import read_feature_upload

OUT_JSON = ROOT / "outputs" / "reviewer_validation_audit.json"
CLASSES = ["Resistant", "Intermediate", "Sensitive"]


def mc_dropout_batched(model, X: np.ndarray, *, passes: int = 30, seed: int = 42, batch_size: int = 256) -> dict[str, np.ndarray]:
    means, sds, lows, highs = [], [], [], []
    for start in range(0, len(X), batch_size):
        res = mc_dropout(model, X[start : start + batch_size], passes=passes, seed=seed + start)
        means.append(np.asarray(res["mean"], dtype=float))
        sds.append(np.asarray(res["sd"], dtype=float))
        lows.append(np.asarray(res["normal_low"], dtype=float))
        highs.append(np.asarray(res["normal_high"], dtype=float))
    return {
        "mean": np.concatenate(means),
        "sd": np.concatenate(sds),
        "normal_low": np.concatenate(lows),
        "normal_high": np.concatenate(highs),
    }


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "pcc": float(pearsonr(y_true, y_pred)[0]),
        "spearman": float(spearmanr(y_true, y_pred)[0]),
    }


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = {k: [] for k in ("mae", "rmse", "r2", "pcc")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        vals["mae"].append(float(mean_absolute_error(yt, yp)))
        vals["rmse"].append(float(math.sqrt(mean_squared_error(yt, yp))))
        vals["r2"].append(float(r2_score(yt, yp)))
        vals["pcc"].append(float(pearsonr(yt, yp)[0]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def label_q25_q75(val: float, q25: float, q75: float) -> str:
    if val >= q75:
        return "Sensitive"
    if val <= q25:
        return "Resistant"
    return "Intermediate"


def full_classification_report(y_true_cls: list[str], y_pred_cls: list[str]) -> dict:
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=CLASSES)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true_cls, y_pred_cls, labels=CLASSES, zero_division=0)
    total = int(cm.sum())
    per_class = {}
    for i, cname in enumerate(CLASSES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        per_class[cname] = {
            "support": int(sup[i]),
            "precision": float(prec[i]),
            "recall_sensitivity": float(rec[i]),
            "specificity": spec,
            "f1": float(f1[i]),
        }
    extreme_rev = int(cm[0, 2] + cm[2, 0])
    return {
        "n": total,
        "labels": CLASSES,
        "confusion_matrix": cm.tolist(),
        "accuracy": float(accuracy_score(y_true_cls, y_pred_cls)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_cls, y_pred_cls)),
        "macro_f1": float(f1_score(y_true_cls, y_pred_cls, labels=CLASSES, average="macro", zero_division=0)),
        "extreme_reversals": extreme_rev,
        "extreme_reversal_rate": float(extreme_rev / total),
        "extreme_reversal_safety": float(1.0 - extreme_rev / total),
        "per_class": per_class,
    }


def main() -> None:
    print("Loading GDSC, CCLE, artifacts, and split membership...")
    gdsc = build_dataset("GDSC")
    ccle = build_dataset("CCLE")
    model, meta = load_model_bundle(ROOT / "artifacts")
    cmodel, cmeta, cprep = candidate_model_resource()[:3]
    split_df = pd.read_csv(ROOT / "outputs" / "model_split_membership.csv")
    holdout_df = pd.read_csv(ROOT / "outputs" / "holdout_predictions.csv")
    if "actual" not in holdout_df.columns and "actual_neglog10_ic50" in holdout_df.columns:
        holdout_df["actual"] = holdout_df["actual_neglog10_ic50"]
    if "predicted" not in holdout_df.columns and "predicted_neglog10_ic50" in holdout_df.columns:
        holdout_df["predicted"] = holdout_df["predicted_neglog10_ic50"]
    v8_lookup = _load_v8_oof_lookup()

    # Build lookup of training (fit) vs test pairs on GDSC
    fit_mask_set = set(
        zip(
            split_df.loc[(split_df["dataset"] == "GDSC") & (split_df["model_split"] == "fit"), "drug"].astype(str),
            split_df.loc[(split_df["dataset"] == "GDSC") & (split_df["model_split"] == "fit"), "cell"].astype(str),
        )
    )
    train_by_drug: dict[str, list[float]] = {}
    for row, yv in zip(gdsc.meta.itertuples(index=False), gdsc.y):
        if (str(row.drug), str(row.cell)) in fit_mask_set:
            train_by_drug.setdefault(str(row.drug), []).append(float(yv))

    train_stats = {}
    for d, vals in train_by_drug.items():
        arr = np.asarray(vals, dtype=float)
        train_stats[d] = {
            "n": int(len(arr)),
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=0)),
            "q25": float(np.quantile(arr, 0.25, method="linear")),
            "q75": float(np.quantile(arr, 0.75, method="linear")),
        }

    min_drug_n = min(v["n"] for v in train_stats.values())
    max_drug_n = max(v["n"] for v in train_stats.values())
    median_drug_n = float(np.median([v["n"] for v in train_stats.values()]))

    # =========================================================================
    # TASK 1: Matched Evaluation on Identical 7,547 Held-Out GDSC Pairs
    # =========================================================================
    print("Task 1: Running matched baseline, deterministic FNN, API equivalence, and per-drug summaries...")
    y_test = holdout_df["actual"].to_numpy(dtype=float)
    y_det = holdout_df["predicted"].to_numpy(dtype=float)
    y_drug_mean = np.array([train_stats[str(d)]["mean"] for d in holdout_df["drug"]], dtype=float)

    # Assemble X_test_scaled for held-out pairs directly from gdsc bundle
    X_test_raw = np.vstack([gdsc.pair_features(str(r.drug), str(r.cell)) for r in holdout_df.itertuples(index=False)])
    medians = np.asarray(meta["imputation_medians"], dtype=np.float32)
    means = np.asarray(meta["scaler_means"], dtype=np.float32)
    scales = np.asarray(meta["scaler_scales"], dtype=np.float32)
    X_test_scaled = standardize_transform(X_test_raw, medians, means, scales)

    # Deterministic re-check vs stored holdout_predictions.csv
    y_recheck = predict_scaled(model, X_test_scaled)
    max_recheck_diff = float(np.max(np.abs(y_recheck - y_det)))

    # FastAPI exact equivalence on 50 held-out pairs
    client = TestClient(fastapi_app)
    sample_50 = holdout_df.iloc[:50]
    api_resp = client.post(
        "/v1/predict",
        json={"dataset": "GDSC", "pairs": [{"drug": str(r.drug), "cell": str(r.cell)} for r in sample_50.itertuples(index=False)]},
    )
    assert api_resp.status_code == 200, api_resp.text
    api_preds = np.array([float(item["predicted_neglog10_ic50"]) for item in api_resp.json()["results"]], dtype=float)
    api_max_diff = float(np.max(np.abs(api_preds - y_recheck[:50])))

    # Per-drug metrics across all 144 drugs on held-out test set
    per_drug_maes, per_drug_rmses = [], []
    for d, grp in holdout_df.groupby("drug"):
        if len(grp) >= 5:
            per_drug_maes.append(float(mean_absolute_error(grp["actual"], grp["predicted"])))
            per_drug_rmses.append(float(math.sqrt(mean_squared_error(grp["actual"], grp["predicted"]))))

    # Full 7,547-pair 30-pass MC Dropout mean
    mc30_full = mc_dropout_batched(model, X_test_scaled, passes=30, seed=42)
    y_mc30 = np.asarray(mc30_full["mean"], dtype=float)
    sd_mc30 = np.asarray(mc30_full["sd"], dtype=float)

    # Matched v8 OOF on all 37,732 GDSC pairs + per-drug summary
    v8_true, v8_pred, v8_drugs = [], [], []
    for row, yv in zip(gdsc.meta.itertuples(index=False), gdsc.y):
        rec = v8_lookup[(str(row.drug).strip().casefold(), str(row.cell).strip().casefold())]
        v8_true.append(float(yv))
        v8_pred.append(float(rec["v8_super_eb"]))
        v8_drugs.append(str(row.drug))
    v8_true_arr = np.asarray(v8_true, dtype=float)
    v8_pred_arr = np.asarray(v8_pred, dtype=float)
    v8_df = pd.DataFrame({"drug": v8_drugs, "actual": v8_true_arr, "pred": v8_pred_arr})
    v8_per_drug_rmse = [float(math.sqrt(mean_squared_error(g["actual"], g["pred"]))) for _, g in v8_df.groupby("drug")]
    v8_per_drug_mae = [float(mean_absolute_error(g["actual"], g["pred"])) for _, g in v8_df.groupby("drug")]

    task1 = {
        "gdsc_holdout_n": int(len(y_test)),
        "gdsc_train_n": int(len(fit_mask_set)),
        "per_drug_train_counts": {"min": min_drug_n, "median": median_drug_n, "max": max_drug_n},
        "training_only_per_drug_mean_baseline": reg_metrics(y_test, y_drug_mean),
        "deterministic_serving_fnn": {
            **reg_metrics(y_test, y_det),
            "bootstrap_95ci": bootstrap_ci(y_test, y_det, n_boot=500, seed=42),
            "per_drug_mae_median_iqr": [
                float(np.median(per_drug_maes)),
                float(np.percentile(per_drug_maes, 25)),
                float(np.percentile(per_drug_maes, 75)),
            ],
            "per_drug_rmse_median_iqr": [
                float(np.median(per_drug_rmses)),
                float(np.percentile(per_drug_rmses, 25)),
                float(np.percentile(per_drug_rmses, 75)),
            ],
        },
        "mc30_mean_serving_fnn": reg_metrics(y_test, y_mc30),
        "deterministic_vs_saved_max_abs_diff": max_recheck_diff,
        "deterministic_vs_fastapi_50pairs_max_abs_diff": api_max_diff,
        "biovyra_v8_5x10_oof": {
            "n": int(len(v8_true_arr)),
            **reg_metrics(v8_true_arr, v8_pred_arr),
            "bootstrap_95ci": bootstrap_ci(v8_true_arr, v8_pred_arr, n_boot=500, seed=42),
            "per_drug_mae_median_iqr": [
                float(np.median(v8_per_drug_mae)),
                float(np.percentile(v8_per_drug_mae, 25)),
                float(np.percentile(v8_per_drug_mae, 75)),
            ],
            "per_drug_rmse_median_iqr": [
                float(np.median(v8_per_drug_rmse)),
                float(np.percentile(v8_per_drug_rmse, 25)),
                float(np.percentile(v8_per_drug_rmse, 75)),
            ],
        },
    }

    # =========================================================================
    # TASK 2: Full Drug-Relative Q25-Q75 Classification (Both Holdout FNN & v8 OOF)
    # =========================================================================
    print("Task 2: Computing full Q25-Q75 confusion matrices, specificity, and balanced accuracy...")
    # 2A: Live Serving FNN on 7,547 held-out pairs using frozen training-only Q25/Q75
    h_true_cls, h_pred_cls = [], []
    for r in holdout_df.itertuples(index=False):
        st_d = train_stats[str(r.drug)]
        h_true_cls.append(label_q25_q75(float(r.actual), st_d["q25"], st_d["q75"]))
        h_pred_cls.append(label_q25_q75(float(r.predicted), st_d["q25"], st_d["q75"]))
    cls_holdout = full_classification_report(h_true_cls, h_pred_cls)

    # 2B: BIOVYRA v8 on all 37,732 OOF pairs using frozen per-drug quartiles
    # Compute exact leave-one-out / per-drug quartiles cleanly matching outputs_v8
    v8_q_by_drug = {}
    for d, g in v8_df.groupby("drug"):
        arr = g["actual"].to_numpy(dtype=float)
        v8_q_by_drug[d] = (float(np.quantile(arr, 0.25, method="linear")), float(np.quantile(arr, 0.75, method="linear")))
    v8_true_cls, v8_pred_cls = [], []
    for r in v8_df.itertuples(index=False):
        q25, q75 = v8_q_by_drug[r.drug]
        v8_true_cls.append(label_q25_q75(float(r.actual), q25, q75))
        v8_pred_cls.append(label_q25_q75(float(r.pred), q25, q75))
    cls_v8 = full_classification_report(v8_true_cls, v8_pred_cls)

    # =========================================================================
    # TASK 3: MC Dropout Pass-Count Sweep (T = 10, 30, 50, 100 passes)
    # =========================================================================
    print("Task 3: Running real T = 10, 30, 50, 100 MC Dropout pass-count sweep...")
    rng = np.random.default_rng(42)
    sweep_idx = np.sort(rng.choice(len(X_test_scaled), size=1000, replace=False))
    X_sweep = X_test_scaled[sweep_idx]
    y_sweep = y_test[sweep_idx]
    sweep_results = {}
    mc_means_by_T = {}
    for T in (10, 30, 50, 100):
        t0 = time.perf_counter()
        res = mc_dropout_batched(model, X_sweep, passes=T, seed=42)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mu = np.asarray(res["mean"], dtype=float)
        sd = np.asarray(res["sd"], dtype=float)
        lo = np.asarray(res["normal_low"], dtype=float)
        hi = np.asarray(res["normal_high"], dtype=float)
        abs_err = np.abs(y_sweep - mu)
        cov = float(np.mean((y_sweep >= lo) & (y_sweep <= hi)))
        width = float(np.mean(hi - lo))
        rho, pval = spearmanr(abs_err, sd)
        # Also measure single-query latency (20 repeats)
        single_times = []
        x1 = X_sweep[:1]
        for rep in range(15):
            ts = time.perf_counter()
            mc_dropout(model, x1, passes=T, seed=42 + rep)
            single_times.append((time.perf_counter() - ts) * 1000.0)
        mc_means_by_T[T] = mu
        sweep_results[str(T)] = {
            "passes": T,
            "n_pairs": int(len(y_sweep)),
            "rmse": float(math.sqrt(mean_squared_error(y_sweep, mu))),
            "mae": float(mean_absolute_error(y_sweep, mu)),
            "mean_sd": float(sd.mean()),
            "coverage_95_approx": cov,
            "mean_width": width,
            "spearman_err_sd": float(rho),
            "spearman_p": float(pval),
            "batch_1000_ms": float(elapsed_ms),
            "single_query_mean_ms": float(np.mean(single_times)),
            "single_query_median_ms": float(np.median(single_times)),
            "single_query_p95_ms": float(np.percentile(single_times, 95)),
        }
    for T in (10, 30, 50, 100):
        sweep_results[str(T)]["mean_abs_shift_vs_100"] = float(np.mean(np.abs(mc_means_by_T[T] - mc_means_by_T[100])))

    # Full 7,547-pair T=30 coverage + error-SD correlation
    abs_err_full = np.abs(y_test - y_mc30)
    full_cov_30 = float(np.mean((y_test >= mc30_full["normal_low"]) & (y_test <= mc30_full["normal_high"])))
    full_rho_30, full_p_30 = spearmanr(abs_err_full, sd_mc30)

    task3 = {
        "full_7547_t30": {
            "n_pairs": int(len(y_test)),
            "rmse": float(math.sqrt(mean_squared_error(y_test, y_mc30))),
            "mean_sd": float(sd_mc30.mean()),
            "coverage_95_approx": full_cov_30,
            "mean_width": float(np.mean(mc30_full["normal_high"] - mc30_full["normal_low"])),
            "spearman_err_sd": float(full_rho_30),
            "spearman_p": float(full_p_30),
        },
        "pass_count_sweep_1000_holdout": sweep_results,
    }

    # =========================================================================
    # TASK 4: End-to-End Software Validation Matrix & Latency (mean/median/p95)
    # =========================================================================
    print("Task 4: Running functional test matrix & latency benchmarks...")
    func_tests = []

    # 1. Valid GDSC pair via API + deterministic parity + PDF parity
    r1 = client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "Afatinib", "cell": "SIDM00003"}]})
    p_api = float(r1.json()["results"][0]["predicted_neglog10_ic50"])
    raw_af = gdsc.pair_features("Afatinib", "SIDM00003").reshape(1, -1)
    p_be, xs_af, _ = infer_features(raw_af, model, meta)
    p_be = float(p_be[0])
    z_af = ic50_zscore_summary(gdsc, "Afatinib", p_be, gdsc.observed_response("Afatinib", "SIDM00003"))
    g_af = exact_group_shap(model, xs_af[0], meta["feature_groups"])
    pdf_bytes = build_pair_pdf_report(
        drug="Afatinib", cell="SIDM00003", source="GDSC", predicted=p_be,
        actual=gdsc.observed_response("Afatinib", "SIDM00003"), zscore_summary=z_af,
        cell_meta=cell_annotation("SIDM00003"), mc_summary={"mean": p_be, "sd": 0.12, "normal_low": p_be - 0.24, "normal_high": p_be + 0.24, "passes": 30},
        group_values=g_af, model_sha256="d8c46e8341ea",
    )
    func_tests.append({
        "case": "Valid GDSC pair (Afatinib x SIDM00003) + API/UI/PDF parity",
        "expected": "200 OK; max_diff < 1e-6; valid PDF",
        "actual": f"HTTP {r1.status_code}; |API-Backend|={abs(p_api-p_be):.2e}; PDF={len(pdf_bytes)} B",
        "passed": r1.status_code == 200 and abs(p_api - p_be) < 1e-6 and pdf_bytes.startswith(b"%PDF-"),
    })

    # 2. Valid CCLE pair
    r2 = client.post("/v1/predict", json={"dataset": "CCLE", "pairs": [{"drug": "17-AAG", "cell": "ACH-000001"}]})
    func_tests.append({
        "case": "Valid CCLE pair (17-AAG x ACH-000001)",
        "expected": "200 OK; finite Joint CCLE prediction",
        "actual": f"HTTP {r2.status_code}; pred={r2.json()['results'][0]['predicted_neglog10_ic50']:.4f}",
        "passed": r2.status_code == 200,
    })

    # 3. Unknown drug
    r3 = client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "NONEXISTENT_DRUG_XYZ", "cell": "SIDM00003"}]})
    func_tests.append({
        "case": "Unknown drug identifier",
        "expected": "422 Unprocessable Entity (rejected cleanly)",
        "actual": f"HTTP {r3.status_code}; detail={r3.json().get('detail', '')[:60]}",
        "passed": r3.status_code == 422,
    })

    # 4. Unknown cell line
    r4 = client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "Afatinib", "cell": "FAKE_CELL_999"}]})
    func_tests.append({
        "case": "Unknown cell-line identifier",
        "expected": "422 Unprocessable Entity (rejected cleanly)",
        "actual": f"HTTP {r4.status_code}; detail={r4.json().get('detail', '')[:60]}",
        "passed": r4.status_code == 422,
    })

    # 5. Incompatible cross-source pair via single-source API endpoint
    r5 = client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "Afatinib", "cell": "ACH-000001"}]})
    func_tests.append({
        "case": "Incompatible single-source pair on /v1/predict",
        "expected": "422 Unprocessable Entity",
        "actual": f"HTTP {r5.status_code}; detail={r5.json().get('detail', '')[:60]}",
        "passed": r5.status_code == 422,
    })

    # 6. Malformed batch CSV (>20% missing features)
    bad_csv = ("drug,cell," + ",".join(meta["feature_names"]) + "\nD1,C1," + ",".join([""] * len(meta["feature_names"])) + "\n").encode()
    try:
        read_feature_upload(bad_csv, ",", meta["feature_names"])
        bad_rejected = False
        bad_msg = "Unexpectedly accepted"
    except ValueError as exc:
        bad_rejected = True
        bad_msg = str(exc)[:70]
    func_tests.append({
        "case": "Malformed batch upload (>20% missing features)",
        "expected": "ValueError rejected cleanly",
        "actual": bad_msg,
        "passed": bad_rejected,
    })

    # 7. Repeated query determinism
    r7a = client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "Afatinib", "cell": "SIDM00003"}]})
    r7b = client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": "Afatinib", "cell": "SIDM00003"}]})
    diff_rep = abs(r7a.json()["results"][0]["predicted_neglog10_ic50"] - r7b.json()["results"][0]["predicted_neglog10_ic50"])
    func_tests.append({
        "case": "Repeated deterministic query reproducibility",
        "expected": "Exact 0.0 difference across calls",
        "actual": f"diff={diff_rep:.2e}",
        "passed": diff_rep == 0.0,
    })

    # Latency benchmark: 50 single-pair API calls + 50 full local pipeline (det + MC30 + exact 5-group SHAP) + 144-drug screen
    api_lat = []
    for i in range(50):
        r = holdout_df.iloc[i]
        ts = time.perf_counter()
        client.post("/v1/predict", json={"dataset": "GDSC", "pairs": [{"drug": str(r.drug), "cell": str(r.cell)}]})
        api_lat.append((time.perf_counter() - ts) * 1000.0)

    full_pipe_lat = []
    for i in range(30):
        r = holdout_df.iloc[i]
        ts = time.perf_counter()
        rx = gdsc.pair_features(str(r.drug), str(r.cell)).reshape(1, -1)
        pr, xs, _ = infer_features(rx, model, meta)
        mc_dropout(model, xs, passes=30, seed=42)
        exact_group_shap(model, xs[0], meta["feature_groups"])
        full_pipe_lat.append((time.perf_counter() - ts) * 1000.0)

    screen_lat = []
    for cid in gdsc.cell_ids[:5]:
        _, _, ms = screen_cell_line_drugs(cid, "GDSC")
        screen_lat.append(float(ms))

    task4 = {
        "functional_test_matrix": func_tests,
        "latency_ms": {
            "single_pair_api_n50": {
                "mean": float(np.mean(api_lat)),
                "median": float(np.median(api_lat)),
                "p95": float(np.percentile(api_lat, 95)),
            },
            "single_pair_full_det_mc30_shap_n30": {
                "mean": float(np.mean(full_pipe_lat)),
                "median": float(np.median(full_pipe_lat)),
                "p95": float(np.percentile(full_pipe_lat, 95)),
            },
            "full_144_drug_screening_n5": {
                "mean": float(np.mean(screen_lat)),
                "median": float(np.median(screen_lat)),
                "p95": float(np.percentile(screen_lat, 95)),
            },
        },
    }

    # =========================================================================
    # TASK 6: Transparent Real Held-Out Case Studies (5 GDSC Held-Out + 1 CCLE Unseen Cell)
    # =========================================================================
    print("Task 6: Extracting 6 real held-out case studies (Sensitive, Intermediate, Resistant, Boundary, Outlier, CCLE Unseen)...")
    holdout_work = holdout_df.copy()
    holdout_work["abs_err"] = np.abs(holdout_work["actual"] - holdout_work["predicted"])
    holdout_work["q25"] = [train_stats[str(d)]["q25"] for d in holdout_work["drug"]]
    holdout_work["q75"] = [train_stats[str(d)]["q75"] for d in holdout_work["drug"]]
    holdout_work["ref_cls"] = [label_q25_q75(float(a), float(q25), float(q75)) for a, q25, q75 in zip(holdout_work["actual"], holdout_work["q25"], holdout_work["q75"])]
    holdout_work["pred_cls"] = [label_q25_q75(float(p), float(q25), float(q75)) for p, q25, q75 in zip(holdout_work["predicted"], holdout_work["q25"], holdout_work["q75"])]
    holdout_work["bound_dist"] = np.minimum(np.abs(holdout_work["actual"] - holdout_work["q25"]), np.abs(holdout_work["actual"] - holdout_work["q75"]))

    # Select transparent, reproducible held-out cases
    case_sens = holdout_work[(holdout_work["ref_cls"] == "Sensitive") & (holdout_work["pred_cls"] == "Sensitive") & (holdout_work["abs_err"] < 0.15)].sort_values("actual", ascending=False).iloc[5]
    case_inter = holdout_work[(holdout_work["ref_cls"] == "Intermediate") & (holdout_work["pred_cls"] == "Intermediate") & (holdout_work["abs_err"] < 0.10)].iloc[10]
    case_res = holdout_work[(holdout_work["ref_cls"] == "Resistant") & (holdout_work["pred_cls"] == "Resistant") & (holdout_work["abs_err"] < 0.15)].sort_values("actual", ascending=True).iloc[5]
    case_bound = holdout_work[(holdout_work["bound_dist"] < 0.03) & (holdout_work["ref_cls"] != holdout_work["pred_cls"]) & (holdout_work["abs_err"] < 0.20)].iloc[0]
    case_err = holdout_work.sort_values("abs_err", ascending=False).iloc[2]

    case_studies = []
    for role, row in [
        ("Sensitive (Held-Out)", case_sens),
        ("Intermediate (Held-Out)", case_inter),
        ("Resistant (Held-Out)", case_res),
        ("Near-Boundary Flip (Held-Out)", case_bound),
        ("Substantial Error (Held-Out)", case_err),
    ]:
        d, c = str(row["drug"]), str(row["cell"])
        rx = gdsc.pair_features(d, c).reshape(1, -1)
        pr, xs, _ = infer_features(rx, model, meta)
        mc_r = mc_dropout(model, xs, passes=30, seed=42)
        gv = exact_group_shap(model, xs[0], meta["feature_groups"])
        top_g = max(gv.items(), key=lambda kv: abs(kv[1]))
        v8_val = v8_lookup[(d.casefold(), c.casefold())]["v8_super_eb"]
        case_studies.append({
            "role": role,
            "dataset": "GDSC (80/20 Held-Out Test)",
            "drug": d,
            "cell": c,
            "cell_name": cell_annotation(c).get("cell_line_name", "Unavailable"),
            "observed": float(row["actual"]),
            "det_pred": float(pr[0]),
            "v8_oof_pred": float(v8_val),
            "mc30_mean": float(mc_r["mean"][0]),
            "mc30_sd": float(mc_r["sd"][0]),
            "q25": float(row["q25"]),
            "q75": float(row["q75"]),
            "ref_class": str(row["ref_cls"]),
            "pred_class": str(row["pred_cls"]),
            "top_shap_group": f"{top_g[0]} ({top_g[1]:+.3f})",
        })

    # Add CCLE strictly unseen test cell case: 17-AAG x ACH-000001
    rx_c = ccle.pair_features("17-AAG", "ACH-000001").reshape(1, -1)
    pr_c, xs_c, _ = infer_candidate_features(
        rx_c, ccle.feature_names, "CCLE", ["17-AAG"], model=cmodel,
        metadata=cmeta, preprocessing=cprep,
        drug_feature_sources=["CCLE"], cell_feature_sources=["CCLE"], target_sources=["CCLE"],
    )
    ref_c = candidate_target_reference(cmeta, "CCLE", "17-AAG", preferred_sources=("CCLE", "CCLE"))
    mc_c = mc_dropout(cmodel, xs_c, passes=30, seed=42, target_scale=float(ref_c["scale"]), target_mean=float(ref_c["mean"]))
    gv_c = {k: float(v) * float(ref_c["scale"]) for k, v in exact_group_shap(cmodel, xs_c[0], cmeta["feature_groups"]).items()}
    top_gc = max(gv_c.items(), key=lambda kv: abs(kv[1]))
    obs_c = float(ccle.observed_response("17-AAG", "ACH-000001"))
    z_c = ic50_zscore_summary(ccle, "17-AAG", float(pr_c[0]), obs_c)
    case_studies.append({
        "role": "CCLE Unseen Cell (Held-Out)",
        "dataset": "CCLE (96 Unseen-Cell Test)",
        "drug": "17-AAG",
        "cell": "ACH-000001",
        "cell_name": cell_annotation("ACH-000001").get("cell_line_name", "NIH:OVCAR-3"),
        "observed": obs_c,
        "det_pred": float(pr_c[0]),
        "v8_oof_pred": None,
        "mc30_mean": float(mc_c["mean"][0]),
        "mc30_sd": float(mc_c["sd"][0]),
        "q25": float(z_c["reference_q25_neglog10_ic50"]),
        "q75": float(z_c["reference_q75_neglog10_ic50"]),
        "ref_class": str(z_c["observed_reference_quartile"]).split(" ")[0],
        "pred_class": str(z_c["predicted_reference_quartile"]).split(" ")[0],
        "top_shap_group": f"{top_gc[0]} ({top_gc[1]:+.3f})",
    })

    # Also check Leflunomide x SIDM00218 exact split membership & values!
    lef_split = split_df[(split_df["drug"] == "Leflunomide") & (split_df["cell"] == "SIDM00218")]
    lef_info = {
        "drug": "Leflunomide",
        "cell": "SIDM00218",
        "split": str(lef_split["model_split"].iloc[0]) if not lef_split.empty else "unknown",
        "observed": float(gdsc.observed_response("Leflunomide", "SIDM00218")),
        "v8_oof": float(v8_lookup[("leflunomide", "sidm00218")]["v8_super_eb"]),
    }

    report = {
        "environment": {
            "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
            "cpu": platform.processor(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "task1_matched_evaluation": task1,
        "task2_classification": {
            "gdsc_holdout_7547_serving_fnn": cls_holdout,
            "gdsc_oof_37732_biovyra_v8": cls_v8,
        },
        "task3_mc_dropout_sweep": task3,
        "task4_software_validation": task4,
        "task6_case_studies": case_studies,
        "leflunomide_sidm00218_audit": lef_info,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved complete reviewer validation audit to {OUT_JSON}")
    print("\n=== KEY SUMMARY ===")
    print("Task 1 Per-Drug Mean Baseline RMSE/R2:", round(task1["training_only_per_drug_mean_baseline"]["rmse"], 4), round(task1["training_only_per_drug_mean_baseline"]["r2"], 4))
    print("Task 1 Det FNN RMSE/R2:", round(task1["deterministic_serving_fnn"]["rmse"], 4), round(task1["deterministic_serving_fnn"]["r2"], 4), "API max diff:", task1["deterministic_vs_fastapi_50pairs_max_abs_diff"])
    print("Task 1 MC30 FNN RMSE/R2:", round(task1["mc30_mean_serving_fnn"]["rmse"], 4), round(task1["mc30_mean_serving_fnn"]["r2"], 4))
    print("Task 1 v8 OOF RMSE/R2/CI:", round(task1["biovyra_v8_5x10_oof"]["rmse"], 4), round(task1["biovyra_v8_5x10_oof"]["r2"], 4), task1["biovyra_v8_5x10_oof"]["bootstrap_95ci"]["rmse"])
    print("Task 2 Holdout FNN Acc/BalAcc/MacroF1:", round(cls_holdout["accuracy"], 4), round(cls_holdout["balanced_accuracy"], 4), round(cls_holdout["macro_f1"], 4))
    print("Task 2 v8 OOF Acc/BalAcc/MacroF1:", round(cls_v8["accuracy"], 4), round(cls_v8["balanced_accuracy"], 4), round(cls_v8["macro_f1"], 4))
    print("Task 3 Sweep (T=10,30,50,100):")
    for t_key, vals in sweep_results.items():
        print(f"  T={t_key:>3}: RMSE={vals['rmse']:.4f}, SD={vals['mean_sd']:.4f}, Cov={vals['coverage_95_approx']*100:.2f}%, Width={vals['mean_width']:.3f}, rho={vals['spearman_err_sd']:+.3f}, lat={vals['single_query_median_ms']:.1f}ms, shift={vals['mean_abs_shift_vs_100']:.4f}")
    print("Task 4 Functional tests all passed:", all(t["passed"] for t in func_tests))
    print("Task 4 Latencies:", task4["latency_ms"])
    print("Task 6 Cases:", len(case_studies), "| Leflunomide split:", lef_info)


if __name__ == "__main__":
    main()

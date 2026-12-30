"""Q1 Revision Phase 3: X4 Matched Biologically-Disjoint CCLE Transfer & X14 Censoring / Sensitivity.

Evaluates ALL 6 CCLE transfer strategies + weighting sensitivity (w_G/w_C = 0.75/0.25, 0.50/0.50, 0.25/0.75)
on the EXACT SAME confirmed biologically disjoint CCLE test cohort (74 cells, 1,641 pairs; plus 96-cell
source-ID cohort 2,134 pairs reported side-by-side).

Saves auditable artifacts under:
  - experiments/X04_ccle_transfer/
  - experiments/X14_sensitivity/

Never modifies artifacts/model.pt, artifacts/ccle_adapted/model.pt, or train.py.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pathdsp.data import build_dataset, normalize_id
from pathdsp.model import (
    PathDSPFNN,
    load_model_bundle,
    predict_scaled,
    standardize_fit,
    standardize_transform,
)
from scripts.train_domain_adapted import (
    build_feature_layout,
    fit_source_features,
    fit_target_references,
    full_pair_features,
    inverse_target_z,
    materialize_pairs,
    target_z,
    train_model,
)

X4_DIR = ROOT / "experiments" / "X04_ccle_transfer"
X14_DIR = ROOT / "experiments" / "X14_sensitivity"


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(yt, yp))
    return {
        "n": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "pcc": float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
        "spearman": float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
    }


def train_raw_fnn(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    *,
    seed: int = 2026,
    max_epochs: int = 55,
    init_state: dict | None = None,
    lr: float = 4e-4,
) -> PathDSPFNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    model = PathDSPFNN(x_tr.shape[1])
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))
    else:
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr.reshape(-1, 1))),
        batch_size=256,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(torch.from_numpy(x_va)).squeeze(1).cpu().numpy()
            vloss = float(np.sqrt(np.mean((pv - y_va) ** 2)))
        if vloss < best_loss - 1e-5:
            best_loss = vloss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def run_x4_ccle_transfer() -> dict:
    t0 = time.perf_counter()
    X4_DIR.mkdir(parents=True, exist_ok=True)
    gdsc = build_dataset("GDSC")
    ccle = build_dataset("CCLE")

    # Load exact canonical strict biologically disjoint CCLE cohort from X5
    x5 = json.loads((ROOT / "experiments" / "X05_identity" / "x5_identity_summary.json").read_text(encoding="utf-8"))
    strict_ccle_cells = set(x5["strict_disjoint_ccle_test_cells"])
    exposed_ccle_cells = set(x5["exposed_ccle_test_cells"])
    unresolved_ccle_cells = set(x5["unresolved_ccle_test_cells"])

    # Load exact split_membership from artifacts/ccle_adapted
    split_df = pd.read_csv(ROOT / "artifacts" / "ccle_adapted" / "split_membership.csv")
    g_split = {
        part: set(split_df.loc[(split_df["dataset"] == "GDSC") & (split_df["model_split"] == part), "cell"].astype(str))
        for part in ("train", "valid", "test")
    }
    c_split = {
        part: set(split_df.loc[(split_df["dataset"] == "CCLE") & (split_df["model_split"] == part), "cell"].astype(str))
        for part in ("train", "valid", "test")
    }

    g_cells_arr = gdsc.meta["cell"].astype(str).to_numpy()
    c_cells_arr = ccle.meta["cell"].astype(str).to_numpy()
    g_idx = {p: np.flatnonzero(np.isin(g_cells_arr, list(g_split[p]))) for p in ("train", "valid", "test")}
    c_idx = {p: np.flatnonzero(np.isin(c_cells_arr, list(c_split[p]))) for p in ("train", "valid", "test")}

    # Masks inside CCLE test (96 source-ID cells -> 74 strict disjoint cells)
    ccle_te_cells = c_cells_arr[c_idx["test"]]
    mask_strict = np.isin(ccle_te_cells, list(strict_ccle_cells))
    mask_exposed = np.isin(ccle_te_cells, list(exposed_ccle_cells))
    mask_unresolved = np.isin(ccle_te_cells, list(unresolved_ccle_cells))

    y_ccle_te = ccle.y[c_idx["test"]].astype(np.float64)
    y_ccle_strict = y_ccle_te[mask_strict]
    print(
        f"[X4] Frozen CCLE test cohort: 96 source-ID cells ({len(y_ccle_te)} pairs) -> "
        f"74 strict biologically disjoint cells ({len(y_ccle_strict)} pairs), "
        f"6 exposed ({int(mask_exposed.sum())} pairs), 16 unresolved ({int(mask_unresolved.sum())} pairs).",
        flush=True,
    )

    # Align features identically to train_domain_adapted.py
    common, drug_names, cell_names, selected_groups, group_by_name = build_feature_layout(gdsc, ccle)
    g_dm, g_cm, _, _ = fit_source_features(gdsc, g_idx["train"], drug_names, cell_names, group_by_name)
    c_dm, c_cm, _, _ = fit_source_features(ccle, c_idx["train"], drug_names, cell_names, group_by_name)

    Xg_tr = materialize_pairs(gdsc, g_idx["train"], g_dm, g_cm)
    Xg_va = materialize_pairs(gdsc, g_idx["valid"], g_dm, g_cm)
    Xg_te = materialize_pairs(gdsc, g_idx["test"], g_dm, g_cm)
    Xc_tr = materialize_pairs(ccle, c_idx["train"], c_dm, c_cm)
    Xc_va = materialize_pairs(ccle, c_idx["valid"], c_dm, c_cm)
    Xc_te = materialize_pairs(ccle, c_idx["test"], c_dm, c_cm)

    g_refs = fit_target_references(gdsc, g_idx["train"])
    c_refs = fit_target_references(ccle, c_idx["train"])
    yg_tr_z, _ = target_z(gdsc, g_idx["train"], g_refs)
    yg_va_z, _ = target_z(gdsc, g_idx["valid"], g_refs)
    yc_tr_z, _ = target_z(ccle, c_idx["train"], c_refs)
    yc_va_z, _ = target_z(ccle, c_idx["valid"], c_refs)

    preds_ccle_te: dict[str, np.ndarray] = {}

    # 1. Zero-Shot GDSC-Only FNN (exact saved artifacts/model.pt on the exact 1,641 strict CCLE pairs!)
    serving_model, serving_meta = load_model_bundle(ROOT / "artifacts")
    s_med = np.asarray(serving_meta["imputation_medians"], dtype=np.float32)
    s_mean = np.asarray(serving_meta["scaler_means"], dtype=np.float32)
    s_scale = np.asarray(serving_meta["scaler_scales"], dtype=np.float32)
    X_ccle_te_raw = full_pair_features(ccle, c_idx["test"])
    preds_ccle_te["1_zero_shot_gdsc_fnn"] = predict_scaled(
        serving_model, standardize_transform(X_ccle_te_raw, s_med, s_mean, s_scale)
    ).astype(np.float64)

    # 2. CCLE Per-Drug Training Mean (strictly fit on CCLE train)
    c_tr_drugs = ccle.meta.iloc[c_idx["train"]]["drug"].astype(str).map(normalize_id).to_numpy()
    c_te_drugs = ccle.meta.iloc[c_idx["test"]]["drug"].astype(str).map(normalize_id).to_numpy()
    c_global_mean = float(ccle.y[c_idx["train"]].mean())
    c_drug_mean = {}
    for d in np.unique(c_tr_drugs):
        c_drug_mean[d] = float(ccle.y[c_idx["train"]][c_tr_drugs == d].mean())
    preds_ccle_te["2_ccle_drug_mean"] = np.array([c_drug_mean.get(d, c_global_mean) for d in c_te_drugs], dtype=np.float64)

    # 3. CCLE-Only FNN (raw -log10(IC50), trained strictly on CCLE train/valid)
    print("  [X4] Training 3_ccle_only_fnn...", flush=True)
    sc_c = standardize_fit(Xc_tr)
    m_ccle_only = train_raw_fnn(
        standardize_transform(Xc_tr, *sc_c),
        ccle.y[c_idx["train"]].astype(np.float32),
        standardize_transform(Xc_va, *sc_c),
        ccle.y[c_idx["valid"]].astype(np.float32),
        seed=2026,
        max_epochs=60,
    )
    preds_ccle_te["3_ccle_only_fnn"] = predict_scaled(m_ccle_only, standardize_transform(Xc_te, *sc_c)).astype(np.float64)

    # 4. Naive Pooled GDSC + CCLE FNN (raw -log10(IC50), NO per-source target standardization)
    print("  [X4] Training 4_naive_pooled_fnn...", flush=True)
    X_pool_tr = np.concatenate([Xg_tr, Xc_tr], axis=0)
    y_pool_tr = np.concatenate([gdsc.y[g_idx["train"]], ccle.y[c_idx["train"]]], axis=0).astype(np.float32)
    sc_pool = standardize_fit(X_pool_tr)
    m_naive = train_raw_fnn(
        standardize_transform(X_pool_tr, *sc_pool),
        y_pool_tr,
        standardize_transform(Xc_va, *sc_pool),
        ccle.y[c_idx["valid"]].astype(np.float32),
        seed=2026,
        max_epochs=55,
    )
    preds_ccle_te["4_naive_pooled_fnn"] = predict_scaled(m_naive, standardize_transform(Xc_te, *sc_pool)).astype(np.float64)

    # 5. GDSC-Pretrained FNN Fine-Tuned on CCLE Train (transfer learning baseline)
    print("  [X4] Training 5_gdsc_pretrained_finetuned_ccle...", flush=True)
    sc_g = standardize_fit(Xg_tr)
    m_gdsc_pre = train_raw_fnn(
        standardize_transform(Xg_tr, *sc_g),
        gdsc.y[g_idx["train"]].astype(np.float32),
        standardize_transform(Xg_va, *sc_g),
        gdsc.y[g_idx["valid"]].astype(np.float32),
        seed=2026,
        max_epochs=45,
    )
    m_ft = train_raw_fnn(
        standardize_transform(Xc_tr, *sc_g),
        ccle.y[c_idx["train"]].astype(np.float32),
        standardize_transform(Xc_va, *sc_g),
        ccle.y[c_idx["valid"]].astype(np.float32),
        seed=2027,
        max_epochs=45,
        init_state=m_gdsc_pre.state_dict(),
        lr=2e-4,
    )
    preds_ccle_te["5_gdsc_finetuned_on_ccle"] = predict_scaled(m_ft, standardize_transform(Xc_te, *sc_g)).astype(np.float64)

    # 6. Proposed Source-Calibrated Joint GDSC+CCLE FNN — saved 0.75/0.25 + sensitivity 0.50/0.50 & 0.25/0.75
    saved_ccle_df = pd.read_csv(ROOT / "artifacts" / "ccle_adapted" / "ccle_heldout_predictions.csv")
    # Align saved predictions strictly by (drug, cell) to c_idx["test"]
    saved_map = {
        (normalize_id(r.drug), str(r.cell).strip()): float(r.candidate_predicted_neglog10_ic50)
        for r in saved_ccle_df.itertuples(index=False)
    }
    preds_ccle_te["6a_source_calibrated_joint_wG75_wC25_saved"] = np.array(
        [
            saved_map[(normalize_id(ccle.meta.iloc[idx]["drug"]), str(ccle.meta.iloc[idx]["cell"]).strip())]
            for idx in c_idx["test"]
        ],
        dtype=np.float64,
    )

    # Weighting sensitivity grid: w_G=0.50/w_C=0.50 and w_G=0.25/w_C=0.75
    X_joint_tr = np.concatenate([Xg_tr, Xc_tr], axis=0)
    y_joint_tr_z = np.concatenate([yg_tr_z, yc_tr_z], axis=0)
    sc_joint = standardize_fit(X_joint_tr)
    X_joint_tr_s = standardize_transform(X_joint_tr, *sc_joint)
    val_by_src = {
        "GDSC": (standardize_transform(Xg_va, *sc_joint), yg_va_z),
        "CCLE": (standardize_transform(Xc_va, *sc_joint), yc_va_z),
    }

    gdsc_preservation = {}
    for w_g, label in ((0.50, "6b_source_calibrated_joint_wG50_wC50"), (0.25, "6c_source_calibrated_joint_wG25_wC75")):
        w_c = 1.0 - w_g
        print(f"  [X4] Training {label} (w_G={w_g:.2f}, w_C={w_c:.2f})...", flush=True)
        weights = np.concatenate([
            np.full(len(Xg_tr), w_g / len(Xg_tr), dtype=np.float64),
            np.full(len(Xc_tr), w_c / len(Xc_tr), dtype=np.float64),
        ])
        m_j, _, _, _ = train_model(
            X_joint_tr_s,
            y_joint_tr_z,
            val_by_src,
            weights,
            seed=2026,
            max_epochs=55,
        )
        p_c_z = predict_scaled(m_j, standardize_transform(Xc_te, *sc_joint))
        p_c_orig, _ = inverse_target_z(ccle, c_idx["test"], p_c_z, c_refs)
        preds_ccle_te[label] = p_c_orig.astype(np.float64)

        p_g_z = predict_scaled(m_j, standardize_transform(Xg_te, *sc_joint))
        p_g_orig, _ = inverse_target_z(gdsc, g_idx["test"], p_g_z, g_refs)
        gdsc_preservation[label] = calc_metrics(gdsc.y[g_idx["test"]], p_g_orig)

    # Evaluate every method on BOTH strict 74-cell (1,641 pairs) and full 96-cell (2,134 pairs) cohorts
    rows = []
    for mname, p_all in preds_ccle_te.items():
        m_strict = calc_metrics(y_ccle_strict, p_all[mask_strict])
        m_all96 = calc_metrics(y_ccle_te, p_all)
        rows.append({
            "method": mname,
            "strict_74cells_n": m_strict["n"],
            "strict_74cells_mae": m_strict["mae"],
            "strict_74cells_rmse": m_strict["rmse"],
            "strict_74cells_r2": m_strict["r2"],
            "strict_74cells_pcc": m_strict["pcc"],
            "strict_74cells_spearman": m_strict["spearman"],
            "source_96cells_n": m_all96["n"],
            "source_96cells_mae": m_all96["mae"],
            "source_96cells_rmse": m_all96["rmse"],
            "source_96cells_r2": m_all96["r2"],
            "source_96cells_pcc": m_all96["pcc"],
            "source_96cells_spearman": m_all96["spearman"],
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(X4_DIR / "x4_matched_ccle_transfer_table.csv", index=False)

    # Save exact paired predictions on all 2,134 CCLE test pairs with strict cohort flag for X8 cluster bootstrap!
    pred_out = pd.DataFrame({
        "drug": ccle.meta.iloc[c_idx["test"]]["drug"].astype(str).to_numpy(),
        "cell": ccle_te_cells,
        "actual": y_ccle_te,
        "is_strict_disjoint_74cells": mask_strict,
        "is_exposed_6cells": mask_exposed,
        "is_unresolved_16cells": mask_unresolved,
        **{f"pred_{k}": v for k, v in preds_ccle_te.items()},
    })
    pred_out.round(6).to_csv(X4_DIR / "x4_ccle_test_predictions.csv", index=False)

    summary = {
        "strict_disjoint_cohort": {"cells": 74, "pairs": int(mask_strict.sum())},
        "source_id_cohort": {"cells": 96, "pairs": int(len(y_ccle_te))},
        "gdsc_heldout_preservation_by_weight": gdsc_preservation,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (X4_DIR / "x4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[X4 STRICT 74-CELL (1,641 PAIRS) MATCHED COMPARISON]\n" + res_df[["method", "strict_74cells_mae", "strict_74cells_rmse", "strict_74cells_r2", "strict_74cells_pcc", "strict_74cells_spearman"]].to_string(index=False), flush=True)
    return summary


def run_x14_censoring_and_sensitivity() -> dict:
    X14_DIR.mkdir(parents=True, exist_ok=True)
    ccle = build_dataset("CCLE")
    pred_df = pd.read_csv(X4_DIR / "x4_ccle_test_predictions.csv")
    strict_df = pred_df[pred_df["is_strict_disjoint_74cells"]].copy()

    # 1. Exact CCLE 8 uM (-log10(8) = -0.90309) right-censoring audit
    cap_val = -np.log10(8.0)  # -0.90308998699
    all_capped = np.abs(ccle.y - cap_val) < 0.002
    strict_capped = np.abs(strict_df["actual"].to_numpy() - cap_val) < 0.002

    censor_rows = []
    for mcol in [c for c in strict_df.columns if c.startswith("pred_")]:
        mname = mcol.replace("pred_", "")
        y_all = strict_df["actual"].to_numpy()
        p_all = strict_df[mcol].to_numpy()
        m_unc = calc_metrics(y_all[~strict_capped], p_all[~strict_capped])
        m_cap = calc_metrics(y_all[strict_capped], p_all[strict_capped])
        censor_rows.append({
            "method": mname,
            "uncensored_n": m_unc["n"],
            "uncensored_mae": m_unc["mae"],
            "uncensored_rmse": m_unc["rmse"],
            "uncensored_r2": m_unc["r2"],
            "uncensored_pcc": m_unc["pcc"],
            "censored_8uM_n": m_cap["n"],
            "censored_8uM_mae": m_cap["mae"],
            "censored_8uM_rmse": m_cap["rmse"],
            "censored_8uM_bias_mean_err": float(np.mean(p_all[strict_capped] - y_all[strict_capped])),
        })
    censor_df = pd.DataFrame(censor_rows)
    censor_df.to_csv(X14_DIR / "x14_ccle_censoring_audit.csv", index=False)

    # 2. Q25/Q75 & min_n sensitivity audit on GDSC v8 OOF (N=37,732) and Serving FNN (N=7,547)
    v8_oof = pd.read_csv(ROOT / "outputs_v8_local" / "out_of_fold_predictions_v8.csv")
    sens_rows = []
    for low_q, high_q, q_label in ((0.20, 0.80, "Q20/Q80"), (0.25, 0.75, "Q25/Q75"), (0.33, 0.67, "Q33/Q67")):
        for min_n in (10, 20, 50):
            # Compute per-drug thresholds strictly out-of-fold (using training folds != fold)
            y_true = v8_oof["actual"].to_numpy()
            y_pred = v8_oof["pred_v8_super_eb"].to_numpy()
            drugs = v8_oof["drug"].astype(str).to_numpy()
            folds = v8_oof["fold"].to_numpy()
            true_cat = np.zeros(len(y_true), dtype=np.int8)  # -1=res, 0=int, +1=sens
            pred_cat = np.zeros(len(y_true), dtype=np.int8)
            valid_mask = np.zeros(len(y_true), dtype=bool)
            for f in np.unique(folds):
                tr = folds != f
                te = folds == f
                for d in np.unique(drugs[te]):
                    d_tr = y_true[tr & (drugs == d)]
                    if len(d_tr) < min_n:
                        continue
                    q_lo, q_hi = np.quantile(d_tr, [low_q, high_q])
                    sel = te & (drugs == d)
                    valid_mask[sel] = True
                    true_cat[sel] = np.where(y_true[sel] >= q_hi, 1, np.where(y_true[sel] <= q_lo, -1, 0))
                    pred_cat[sel] = np.where(y_pred[sel] >= q_hi, 1, np.where(y_pred[sel] <= q_lo, -1, 0))
            n_val = int(valid_mask.sum())
            agree = float(np.mean(true_cat[valid_mask] == pred_cat[valid_mask]))
            extreme_rev_all = float(np.mean(((true_cat == 1) & (pred_cat == -1) | (true_cat == -1) & (pred_cat == 1))[valid_mask]))
            true_ext = valid_mask & (true_cat != 0)
            extreme_rev_given_ext = float(np.mean(((true_cat == 1) & (pred_cat == -1) | (true_cat == -1) & (pred_cat == 1))[true_ext]))
            sens_rows.append({
                "model": "BIOVYRA_v8_OOF",
                "quantiles": q_label,
                "min_n_per_drug": min_n,
                "evaluated_pairs": n_val,
                "three_tier_agreement": agree,
                "extreme_reversal_rate_overall": extreme_rev_all,
                "extreme_reversal_rate_among_true_extremes": extreme_rev_given_ext,
                "n_true_extremes": int(true_ext.sum()),
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(X14_DIR / "x14_quartile_threshold_sensitivity.csv", index=False)

    x14_summary = {
        "ccle_8uM_censoring_value_neglog10": float(cap_val),
        "ccle_all_pairs": int(len(ccle.y)),
        "ccle_all_censored_count": int(all_capped.sum()),
        "ccle_all_censored_pct": float(100.0 * all_capped.mean()),
        "ccle_strict_test_pairs": int(len(strict_df)),
        "ccle_strict_test_censored_count": int(strict_capped.sum()),
        "ccle_strict_test_censored_pct": float(100.0 * strict_capped.mean()),
    }
    (X14_DIR / "x14_summary.json").write_text(json.dumps(x14_summary, indent=2), encoding="utf-8")
    print(f"\n[X14 DONE] CCLE 8uM censoring: {x14_summary['ccle_all_censored_count']}/{x14_summary['ccle_all_pairs']} ({x14_summary['ccle_all_censored_pct']:.1f}%) overall; {x14_summary['ccle_strict_test_censored_count']}/{x14_summary['ccle_strict_test_pairs']} ({x14_summary['ccle_strict_test_censored_pct']:.1f}%) in strict 74-cell test.", flush=True)
    print(sens_df.to_string(index=False), flush=True)
    return x14_summary


if __name__ == "__main__":
    run_x4_ccle_transfer()
    run_x14_censoring_and_sensitivity()

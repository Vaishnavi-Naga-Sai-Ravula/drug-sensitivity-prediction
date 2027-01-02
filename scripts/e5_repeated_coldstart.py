"""E5: Repeated Strict Inductive Cold-Start Evaluation + Full 3x3 Both-Blind Grid + Cluster Sensitivity.

Strictly disables Cell-EASE, Aux9, and ALL response-history features.
Evaluates 4 models on identical grouped splits:
  1. Applicable Entity-Mean Baseline
  2. PathDSP FNN (1,031 Base-5 features)
  3. CatBoost (1,031 Base-5 features)
  4. Inductive BIOVYRA (Enriched Bio: Base-5 + fold-local CRISPR/DiffRank/RNA/Lineage PCA + Target-CRISPR)

Regimes:
  - Cell-Blind: 3 repeated random 3-fold cell-grouped splits (seeds 42, 43, 44; 37,732 pairs/rep)
  - Cancer-Lineage-Blind: deterministic 3-fold Oncotree lineage grouping (37,732 pairs)
  - Drug-Blind: 3 repeated random 3-fold drug-grouped splits (seeds 42, 43, 44; 37,732 pairs/rep)
  - Both-Blind (Full 3x3 Grid): ALL 9 drug-fold x cell-fold intersections covering ALL 37,732 pairs (zero drug & zero cell overlap!)
  - Chemical-Cluster-Blind: 3 repeated 3-fold cluster-grouped splits (cutoff t=0.50) + cluster-threshold sensitivity (t=0.30, 0.50, 0.70)

Outputs saved under experiments/E05_coldstart_repeated/.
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
import torch.nn as nn
from catboost import CatBoostRegressor
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

from pathdsp.cell_context import annotation_catalogue
from pathdsp.model import PathDSPFNN
from scripts.e2_fair_repeated_baselines import twoway_cluster_bootstrap_delta_rmse
from train_v7_paper_fusion import load_enriched_gdsc

E5_DIR = ROOT / "experiments" / "E05_coldstart_repeated"


def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(yt, yp))
    return {
        "n": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(yt, yp)),
        "pcc": float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
        "spearman": float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0,
    }


def _train_fnn_fast(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, *, seed: int = 42, epochs: int = 10, lean_bio: bool = False) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_tr))
    n_va = max(256, int(0.10 * len(X_tr)))
    va_i, tr_i = perm[:n_va], perm[n_va:]
    if lean_bio:
        model = nn.Sequential(
            nn.Linear(X_tr.shape[1], 384), nn.ELU(), nn.Dropout(0.15),
            nn.Linear(384, 192), nn.ELU(), nn.Dropout(0.15),
            nn.Linear(192, 64), nn.ELU(), nn.Linear(64, 1),
        )
    else:
        model = PathDSPFNN(X_tr.shape[1])
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    Xtr_t = torch.from_numpy(X_tr[tr_i].astype(np.float32))
    ytr_t = torch.from_numpy(y_tr[tr_i].astype(np.float32).reshape(-1, 1))
    Xva_t = torch.from_numpy(X_tr[va_i].astype(np.float32))
    yva_np = y_tr[va_i].astype(np.float64)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
    best_vl, best_st, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    bs = 2048
    n_tr = len(tr_i)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_tr)
        Xs = Xtr_t[order]
        ys = ytr_t[order]
        for s in range(0, n_tr, bs):
            opt.zero_grad(set_to_none=True)
            loss = torch.sqrt(torch.mean((model(Xs[s : s + bs]) - ys[s : s + bs]) ** 2) + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t).squeeze(1).cpu().numpy()
            vl = float(np.sqrt(np.mean((pv - yva_np) ** 2)))
        if vl < best_vl - 1e-4:
            best_vl, best_st, stale = vl, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 3:
                break
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_te.astype(np.float32))).squeeze(1).cpu().numpy().astype(np.float64)


def _randomized_group_kfold(group_ids: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign unique groups randomly across n_splits balanced folds with fixed seed."""
    uniq = np.unique(group_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    group_folds = np.array_split(perm, n_splits)
    out = []
    for f in range(n_splits):
        te_groups = set(group_folds[f].tolist())
        te_mask = np.isin(group_ids, list(te_groups))
        tr = np.flatnonzero(~te_mask)
        te = np.flatnonzero(te_mask)
        out.append((tr, te))
    return out


def _eval_split_set(
    regime_label: str,
    folds_list: list[tuple[str, np.ndarray, np.ndarray]],
    data,
    X_1031: np.ndarray,
    X_cell_extra: np.ndarray,
    tcr_pairs: np.ndarray,
    bmode: str,
    seed_offset: int,
    check_mode: str,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    y = data.y.astype(np.float64)
    d_idx, c_idx = data.d_idx, data.c_idx
    n = len(y)
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)

    preds = {
        "entity_mean_baseline": np.full(n, np.nan, dtype=np.float64),
        "pathdsp_fnn_1031": np.full(n, np.nan, dtype=np.float64),
        "catboost_pathdsp_1031": np.full(n, np.nan, dtype=np.float64),
        "inductive_biovyra_enriched": np.full(n, np.nan, dtype=np.float64),
    }
    manifest = []
    for fi, (flab, tr, te) in enumerate(folds_list, start=1):
        # Leakage assertion per fold
        tr_d, te_d = set(d_idx[tr].tolist()), set(d_idx[te].tolist())
        tr_c, te_c = set(c_idx[tr].tolist()), set(c_idx[te].tolist())
        d_ov = len(tr_d & te_d)
        c_ov = len(tr_c & te_c)
        if check_mode == "cell":
            assert c_ov == 0, f"Cell leakage in {regime_label}!"
        elif check_mode == "drug":
            assert d_ov == 0, f"Drug leakage in {regime_label}!"
        elif check_mode == "both":
            assert d_ov == 0 and c_ov == 0, f"Both-blind leakage in {regime_label}!"

        manifest.append({
            "regime": regime_label,
            "fold_label": flab,
            "n_train": int(len(tr)),
            "n_eval": int(len(te)),
            "train_drugs": len(tr_d),
            "eval_drugs": len(te_d),
            "drug_overlap": d_ov,
            "train_cells": len(tr_c),
            "eval_cells": len(te_c),
            "cell_overlap": c_ov,
        })

        y_tr = y[tr]
        mu = float(y_tr.mean())
        if bmode == "drug_mean":
            dm = np.full(n_d, mu, dtype=np.float64)
            for i in range(n_d):
                sel = d_idx[tr] == i
                if np.any(sel):
                    dm[i] = float(y_tr[sel].mean())
            p_base = dm[d_idx[te]]
        elif bmode == "cell_mean":
            cm = np.full(n_c, mu, dtype=np.float64)
            for j in range(n_c):
                sel = c_idx[tr] == j
                if np.any(sel):
                    cm[j] = float(y_tr[sel].mean())
            p_base = cm[c_idx[te]]
        else:
            p_base = np.full(len(te), mu, dtype=np.float64)
        preds["entity_mean_baseline"][te] = p_base

        m1 = X_1031[tr].mean(0)
        s1 = np.where(X_1031[tr].std(0) < 1e-8, 1.0, X_1031[tr].std(0))
        X1_tr = (X_1031[tr] - m1) / s1
        X1_te = (X_1031[te] - m1) / s1

        # PathDSP FNN
        p_fnn = _train_fnn_fast(X1_tr, y_tr, X1_te, seed=seed_offset + fi, epochs=10, lean_bio=False)
        preds["pathdsp_fnn_1031"][te] = p_fnn

        # CatBoost (Base-5 1,031)
        cb_b = CatBoostRegressor(
            iterations=160, depth=6, learning_rate=0.10, l2_leaf_reg=5.0,
            rsm=0.12, border_count=32, random_seed=seed_offset + fi, thread_count=12, verbose=0,
        )
        cb_b.fit(X1_tr, y_tr)
        preds["catboost_pathdsp_1031"][te] = cb_b.predict(X1_te)

        # Inductive BIOVYRA (Enriched Bio, ZERO response history, ZERO Aux9)
        tr_cells = np.unique(c_idx[tr])
        n_comp = min(48, max(8, len(tr_cells) - 2))
        pca = PCA(n_components=n_comp, random_state=seed_offset + fi)
        pca.fit(X_cell_extra[tr_cells])
        Z_tr = pca.transform(X_cell_extra[c_idx[tr]]).astype(np.float32)
        Z_te = pca.transform(X_cell_extra[c_idx[te]]).astype(np.float32)
        Xe_tr = np.hstack([X1_tr, Z_tr, tcr_pairs[tr]])
        Xe_te = np.hstack([X1_te, Z_te, tcr_pairs[te]])

        cb_e = CatBoostRegressor(
            iterations=160, depth=6, learning_rate=0.09, l2_leaf_reg=5.0,
            rsm=0.12, border_count=32, random_seed=seed_offset + 100 + fi, thread_count=12, verbose=0,
        )
        cb_e.fit(Xe_tr, y_tr)
        p_cbe = cb_e.predict(Xe_te)

        xg_e = xgb.XGBRegressor(
            n_estimators=160, max_depth=5, learning_rate=0.08, subsample=0.85,
            colsample_bytree=0.12, max_bin=32, reg_lambda=6.0, tree_method="hist",
            n_jobs=12, random_state=seed_offset + 200 + fi, verbosity=0,
        )
        xg_e.fit(Xe_tr, y_tr)
        p_xge = xg_e.predict(Xe_te)

        p_bfnn = _train_fnn_fast(Xe_tr, y_tr, Xe_te, seed=seed_offset + 300 + fi, epochs=12, lean_bio=True)

        # Ridge on enriched features
        Xt64 = Xe_tr.astype(np.float64)
        p_dim = Xt64.shape[1]
        w_r = np.linalg.solve(Xt64.T @ Xt64 + 600.0 * np.eye(p_dim), Xt64.T @ (y_tr - mu))
        p_rid = mu + Xe_te.astype(np.float64) @ w_r

        preds["inductive_biovyra_enriched"][te] = 0.40 * p_cbe + 0.30 * p_xge + 0.20 * p_bfnn + 0.10 * p_rid

    return preds, manifest


def run_e5() -> dict:
    t0 = time.perf_counter()
    E5_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)

    data = load_enriched_gdsc(bio_bundle=None)
    y = data.y.astype(np.float64)
    d_idx, c_idx = data.d_idx, data.c_idx
    n = len(y)
    X_1031 = np.hstack([data.drug_features[d_idx], data.cell_features[c_idx]]).astype(np.float32)
    X_cell_extra = np.hstack([data.X_crispr_s, data.X_dr_rb, data.X_rb_s, data.X_lineage]).astype(np.float32)
    tcr_pairs = data.target_cr_mat[d_idx, c_idx].astype(np.float32)

    # Lineage mapping
    ann = annotation_catalogue()
    cell_lin = np.array([str(ann.get(cid, {}).get("cancer_lineage", "Other")) for cid in data.cell_ids])
    pair_lin = cell_lin[c_idx]

    # Chemical fingerprint clustering (Ward/Jaccard on 256-bit CHEM descriptors)
    chem = (data.drug_features[:, :256] > 0.5).astype(np.float64)
    Z_link = linkage(pdist(chem, metric="jaccard"), method="average")

    all_manifests = []
    rep_rows = []
    summary_rows = []
    ci_rows = []

    def _process_repeated(regime_name: str, seed_list: list[int], split_fn, bmode: str, check_mode: str):
        model_names = ["entity_mean_baseline", "pathdsp_fnn_1031", "catboost_pathdsp_1031", "inductive_biovyra_enriched"]
        rep_preds = {m: [] for m in model_names}
        for ri, s in enumerate(seed_list):
            t_r = time.perf_counter()
            flist = split_fn(s)
            p_dict, man = _eval_split_set(f"{regime_name}_s{s}", flist, data, X_1031, X_cell_extra, tcr_pairs, bmode, seed_offset=s * 1000, check_mode=check_mode)
            all_manifests.extend(man)
            for m in model_names:
                valid = ~np.isnan(p_dict[m])
                met = _metrics(y[valid], p_dict[m][valid])
                rep_rows.append({"regime": regime_name, "seed": s, "model": m, **met})
                rep_preds[m].append(p_dict[m])
            print(f"  [E5] {regime_name} seed={s} ({ri+1}/{len(seed_list)}) done in {time.perf_counter()-t_r:.1f}s", flush=True)

        # Aggregate mean +/- SD across repeats + paired cluster bootstrap on Repeat-1 (seed 42)
        for m in model_names:
            sub = [r for r in rep_rows if r["regime"] == regime_name and r["model"] == m]
            summary_rows.append({
                "regime": regime_name,
                "n_repeats": len(seed_list),
                "eval_pairs": sub[0]["n"],
                "model": m,
                "rmse_mean": float(np.mean([r["rmse"] for r in sub])),
                "rmse_sd": float(np.std([r["rmse"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0,
                "mae_mean": float(np.mean([r["mae"] for r in sub])),
                "mae_sd": float(np.std([r["mae"] for r in sub], ddof=1)) if len(sub) > 1 else 0.0,
                "r2_mean": float(np.mean([r["r2"] for r in sub])),
                "pcc_mean": float(np.mean([r["pcc"] for r in sub])),
            })
        # Paired two-way cluster CI on average repeat predictions (covering all 37,732 pairs!)
        p_bio_avg = np.nanmean(np.stack(rep_preds["inductive_biovyra_enriched"], axis=0), axis=0)
        for comp in ("entity_mean_baseline", "pathdsp_fnn_1031", "catboost_pathdsp_1031"):
            p_c_avg = np.nanmean(np.stack(rep_preds[comp], axis=0), axis=0)
            valid = (~np.isnan(p_bio_avg)) & (~np.isnan(p_c_avg))
            b = twoway_cluster_bootstrap_delta_rmse(y[valid], p_bio_avg[valid], p_c_avg[valid], d_idx[valid], c_idx[valid], B=2000, seed=5000 + len(ci_rows))
            ci_rows.append({"regime": regime_name, "model_a": "inductive_biovyra_enriched", "model_b": comp, **b})
        s_bio = [r for r in summary_rows if r["regime"] == regime_name and r["model"] == "inductive_biovyra_enriched"][0]
        s_fnn = [r for r in summary_rows if r["regime"] == regime_name and r["model"] == "pathdsp_fnn_1031"][0]
        print(f"[E5] {regime_name} ({len(seed_list)} rep): BIOVYRA RMSE={s_bio['rmse_mean']:.4f}±{s_bio['rmse_sd']:.4f} (R2={s_bio['r2_mean']:.4f}) vs FNN={s_fnn['rmse_mean']:.4f}±{s_fnn['rmse_sd']:.4f}", flush=True)

    # 1. Cell-Blind (3 repeats: seeds 42, 43, 44)
    _process_repeated("cell_blind_3rep", [42, 43, 44], lambda s: [(f"c_f{i+1}", tr, te) for i, (tr, te) in enumerate(_randomized_group_kfold(c_idx, 3, s))], "drug_mean", "cell")

    # 2. Cancer-Lineage-Blind (deterministic 3-fold balanced by lineage size)
    def _lin_splits(_s):
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=3)
        return [(f"lin_f{i+1}", tr, te) for i, (tr, te) in enumerate(gkf.split(np.arange(n), y, groups=pair_lin))]
    _process_repeated("cancer_lineage_blind_fixed", [42], _lin_splits, "drug_mean", "cell")

    # 3. Drug-Blind (3 repeats: seeds 42, 43, 44)
    _process_repeated("drug_blind_3rep", [42, 43, 44], lambda s: [(f"d_f{i+1}", tr, te) for i, (tr, te) in enumerate(_randomized_group_kfold(d_idx, 3, s))], "cell_mean", "drug")

    # 4. Both-Blind FULL 3x3 GRID (9 intersections covering ALL 37,732 pairs!)
    def _both_3x3(s):
        d_folds = _randomized_group_kfold(d_idx, 3, s)
        c_folds = _randomized_group_kfold(c_idx, 3, s + 10)
        grid = []
        for di_f, (tr_d_idx, te_d_idx) in enumerate(d_folds):
            te_d_set = set(d_idx[te_d_idx].tolist())
            for ci_f, (tr_c_idx, te_c_idx) in enumerate(c_folds):
                te_c_set = set(c_idx[te_c_idx].tolist())
                te_m = np.isin(d_idx, list(te_d_set)) & np.isin(c_idx, list(te_c_set))
                tr_m = (~np.isin(d_idx, list(te_d_set))) & (~np.isin(c_idx, list(te_c_set)))
                grid.append((f"grid_d{di_f+1}_c{ci_f+1}", np.flatnonzero(tr_m), np.flatnonzero(te_m)))
        return grid
    _process_repeated("both_blind_3x3_full_grid", [42], _both_3x3, "global_mean", "both")

    # 5. Chemical-Cluster-Blind (t=0.50, 3 repeats) + sensitivity at t=0.30 and t=0.70
    for cutoff, seeds_c, rname in (
        (0.50, [42, 43, 44], "chemical_cluster_t050_3rep"),
        (0.30, [42], "chemical_cluster_t030_sens"),
        (0.70, [42], "chemical_cluster_t070_sens"),
    ):
        cl_drug = fcluster(Z_link, t=cutoff, criterion="distance")
        pair_cl = cl_drug[d_idx]
        n_cl = int(len(np.unique(cl_drug)))
        _process_repeated(f"{rname}_k{n_cl}", seeds_c, lambda s, pcl=pair_cl: [(f"cl_f{i+1}", tr, te) for i, (tr, te) in enumerate(_randomized_group_kfold(pcl, 3, s))], "cell_mean", "drug")

    pd.DataFrame(all_manifests).to_csv(E5_DIR / "e5_fold_manifests_and_leakage.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(E5_DIR / "e5_per_repeat_metrics.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(E5_DIR / "e5_coldstart_summary.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(E5_DIR / "e5_paired_bootstrap_cis.csv", index=False)

    summary = {"experiment": "E5_repeated_strict_coldstart", "elapsed_sec": round(time.perf_counter() - t0, 1)}
    (E5_DIR / "e5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E5 DONE in {summary['elapsed_sec']}s] All repeated cold-start regimes + full 3x3 both-blind grid saved.")
    return summary


if __name__ == "__main__":
    run_e5()

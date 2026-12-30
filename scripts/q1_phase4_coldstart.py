"""Q1 Revision Phase 4: X6 Generalization Regimes (Cell-Blind, Drug-Blind, Both-Blind, Chemical-Cluster, Lineage-Blind).

STRICT INDUCTIVE RULE:
  - Aux9 and all response-history / Cell-EASE features are COMPLETELY DISABLED.
  - Compares 4 models on identical 3-fold grouped splits covering ALL 37,732 GDSC pairs:
      1. Simple Entity-Mean Baseline (Drug/Cell/Global mean applicable to regime)
      2. CatBoost (1,031 PathDSP features)
      3. PathDSP Author FNN (1000->800->500->100->1, ELU, RMSE loss)
      4. Inductive BIOVYRA Enriched-Bio Ensemble (CatBoost + XGBoost + Cholesky Ridge + Bio-FNN
         on PathDSP 1,031 + DepMap CRISPR + DiffRank + Rebuilt RNA-seq + Lineage + Target-CRISPR)

Single-process execution (avoids Windows spawn/OpenMP contention and redundant RAM loads).
Saves auditable artifacts under experiments/X06_coldstart/.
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
from sklearn.model_selection import GroupKFold
import xgboost as xgb

from pathdsp.cell_context import annotation_catalogue
from pathdsp.model import PathDSPFNN
from train_v7_paper_fusion import load_enriched_gdsc

X6_DIR = ROOT / "experiments" / "X06_coldstart"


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


def train_fast_fnn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 16,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_tr))
    n_va = max(256, int(0.10 * len(X_tr)))
    va_i, tr_i = perm[:n_va], perm[n_va:]

    model = PathDSPFNN(X_tr.shape[1])
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    X_tr_t = torch.from_numpy(X_tr[tr_i].astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr[tr_i].astype(np.float32).reshape(-1, 1))
    X_va_t = torch.from_numpy(X_tr[va_i].astype(np.float32))
    y_va_np = y_tr[va_i].astype(np.float64)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    bs = 1024
    n_tr = len(tr_i)

    for _ in range(epochs):
        model.train()
        order = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = order[s : s + bs]
            opt.zero_grad(set_to_none=True)
            loss = torch.sqrt(torch.mean((model(X_tr_t[idx]) - y_tr_t[idx]) ** 2) + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(X_va_t).squeeze(1).cpu().numpy()
            vl = float(np.sqrt(np.mean((pv - y_va_np) ** 2)))
        if vl < best_loss - 1e-4:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 4:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_te.astype(np.float32))).squeeze(1).cpu().numpy().astype(np.float64)


def run_regime(
    regime_name: str,
    folds_list: list[tuple[str, np.ndarray, np.ndarray]],
    data,
    X_1031: np.ndarray,
    X_bio_extra_cell: np.ndarray,
    tcr_pairs: np.ndarray,
    bmode: str,
) -> dict:
    t0 = time.perf_counter()
    y = data.y
    d_idx = data.d_idx
    c_idx = data.c_idx
    n_d, n_c = len(data.drug_ids), len(data.cell_ids)

    all_te, flabs = [], []
    preds = {
        "entity_mean_baseline": [],
        "catboost_pathdsp_1031": [],
        "pathdsp_fnn_1031": [],
        "inductive_biovyra_enriched_bio": [],
    }

    for f_num, (flab, tr, te) in enumerate(folds_list, start=1):
        tf = time.perf_counter()
        y_tr = y[tr]
        mu = float(y_tr.mean())

        # 1. Applicable entity-mean baseline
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

        m1 = X_1031[tr].mean(axis=0)
        s1 = X_1031[tr].std(axis=0)
        s1 = np.where(s1 < 1e-8, 1.0, s1)
        X1_tr = (X_1031[tr] - m1) / s1
        X1_te = (X_1031[te] - m1) / s1

        # 2. CatBoost on 1,031 PathDSP features
        cb_base = CatBoostRegressor(
            iterations=240, depth=6, learning_rate=0.09, l2_leaf_reg=5.0,
            rsm=0.30, border_count=64, random_seed=42 + f_num, thread_count=-1, verbose=0,
        )
        cb_base.fit(X1_tr, y_tr)
        p_cb_base = cb_base.predict(X1_te).astype(np.float64)

        # 3. Matched PathDSP FNN on 1,031 PathDSP features
        p_fnn_base = train_fast_fnn(X1_tr, y_tr, X1_te, seed=100 + f_num, epochs=16)

        # 4. Inductive BIOVYRA Enriched-Bio Ensemble (ZERO response history / ZERO Aux9!)
        tr_cells = np.unique(c_idx[tr])
        bio_m = X_bio_extra_cell[tr_cells].mean(axis=0)
        bio_s = X_bio_extra_cell[tr_cells].std(axis=0)
        bio_s = np.where(bio_s < 1e-8, 1.0, bio_s)
        bio_z_all = (X_bio_extra_cell - bio_m) / bio_s
        n_comp = min(64, len(tr_cells) - 2, bio_z_all.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        pca.fit(bio_z_all[tr_cells])
        bio_pca_all = pca.transform(bio_z_all).astype(np.float32)

        tm = tcr_pairs[tr].mean(axis=0)
        ts = tcr_pairs[tr].std(axis=0)
        ts = np.where(ts < 1e-8, 1.0, ts)
        tcr_tr = (tcr_pairs[tr] - tm) / ts
        tcr_te = (tcr_pairs[te] - tm) / ts

        X_enr_tr = np.hstack([X1_tr, bio_pca_all[c_idx[tr]], tcr_tr]).astype(np.float32)
        X_enr_te = np.hstack([X1_te, bio_pca_all[c_idx[te]], tcr_te]).astype(np.float32)

        cb_enr = CatBoostRegressor(
            iterations=280, depth=6, learning_rate=0.085, l2_leaf_reg=6.0,
            rsm=0.30, border_count=64, random_seed=200 + f_num, thread_count=-1, verbose=0,
        )
        cb_enr.fit(X_enr_tr, y_tr)
        p_cb_e = cb_enr.predict(X_enr_te).astype(np.float64)

        xgb_enr = xgb.XGBRegressor(
            n_estimators=220, max_depth=5, max_bin=128, learning_rate=0.075, subsample=0.8,
            colsample_bytree=0.30, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
            random_state=300 + f_num, verbosity=0,
        )
        xgb_enr.fit(X_enr_tr, y_tr)
        p_xgb_e = xgb_enr.predict(X_enr_te).astype(np.float64)

        XtX = (X_enr_tr.T @ X_enr_tr).astype(np.float64)
        Xty = (X_enr_tr.T @ (y_tr - mu)).astype(np.float64)
        w_rc = np.linalg.solve(XtX + 2000.0 * np.eye(X_enr_tr.shape[1]), Xty)
        p_rc_e = mu + (X_enr_te.astype(np.float64) @ w_rc)

        p_fnn_e = train_fast_fnn(X_enr_tr, y_tr, X_enr_te, seed=400 + f_num, epochs=16)

        p_ind_bio = 0.35 * p_cb_e + 0.30 * p_xgb_e + 0.25 * p_fnn_e + 0.10 * p_rc_e

        all_te.append(te)
        flabs.extend([flab] * len(te))
        preds["entity_mean_baseline"].append(p_base)
        preds["catboost_pathdsp_1031"].append(p_cb_base)
        preds["pathdsp_fnn_1031"].append(p_fnn_base)
        preds["inductive_biovyra_enriched_bio"].append(p_ind_bio)
        print(
            f"  [{regime_name:<22} f{f_num}/{len(folds_list)} in {time.perf_counter()-tf:4.1f}s] "
            f"Base={np.sqrt(mean_squared_error(y[te], p_base)):.4f} | "
            f"CatB={np.sqrt(mean_squared_error(y[te], p_cb_base)):.4f} | "
            f"FNN={np.sqrt(mean_squared_error(y[te], p_fnn_base)):.4f} | "
            f"IndBIO={np.sqrt(mean_squared_error(y[te], p_ind_bio)):.4f}",
            flush=True,
        )

    te_cat = np.concatenate(all_te)
    y_eval = y[te_cat]
    out_df = pd.DataFrame({
        "regime": regime_name,
        "fold_group": flabs,
        "pair_id": te_cat,
        "drug": data.meta["drug"].astype(str).to_numpy()[te_cat],
        "cell": data.meta["cell"].astype(str).to_numpy()[te_cat],
        "actual": y_eval,
        **{f"pred_{m}": np.concatenate(v) for m, v in preds.items()},
    })
    out_df.round(6).to_csv(X6_DIR / f"x6_{regime_name}_predictions.csv", index=False)

    res = {"regime": regime_name, "n_eval_pairs": int(len(y_eval)), "elapsed_s": round(time.perf_counter() - t0, 1)}
    for m in preds:
        res[m] = calc_metrics(y_eval, out_df[f"pred_{m}"].to_numpy())
    print(
        f"==> [{regime_name:<22} DONE | n={len(y_eval):5d} | {res['elapsed_s']:5.1f}s] "
        f"Base={res['entity_mean_baseline']['rmse']:.4f} | CatB={res['catboost_pathdsp_1031']['rmse']:.4f} | "
        f"FNN={res['pathdsp_fnn_1031']['rmse']:.4f} | IndBIO={res['inductive_biovyra_enriched_bio']['rmse']:.4f} "
        f"(R2={res['inductive_biovyra_enriched_bio']['r2']:.4f}, PCC={res['inductive_biovyra_enriched_bio']['pcc']:.4f})",
        flush=True,
    )
    return res


def main() -> None:
    t_all = time.perf_counter()
    torch.set_num_threads(6)
    X6_DIR.mkdir(parents=True, exist_ok=True)
    data = load_enriched_gdsc(bio_bundle=None)
    n = len(data.y)
    d_idx = data.d_idx
    c_idx = data.c_idx
    all_idx = np.arange(n)

    X_1031 = np.hstack([data.drug_features[d_idx], data.cell_features[c_idx]]).astype(np.float32)
    X_bio_extra_cell = np.hstack([data.X_rb_s, data.X_dr_rb, data.X_lineage, data.X_crispr_s]).astype(np.float32)
    tcr_pairs = data.target_cr_mat[d_idx, c_idx, :].astype(np.float32)

    # 3-fold GroupKFold across ALL 37,732 pairs for all 5 cold-start regimes!
    cell_folds = [(f"cell_fold_{i+1}", tr, te) for i, (tr, te) in enumerate(GroupKFold(n_splits=3).split(all_idx, groups=c_idx))]
    drug_folds = [(f"drug_fold_{i+1}", tr, te) for i, (tr, te) in enumerate(GroupKFold(n_splits=3).split(all_idx, groups=d_idx))]

    both_folds = []
    for k in range(3):
        te_c_set = set(c_idx[cell_folds[k][2]].tolist())
        te_d_set = set(d_idx[drug_folds[k][2]].tolist())
        is_te_c = np.isin(c_idx, list(te_c_set))
        is_te_d = np.isin(d_idx, list(te_d_set))
        both_folds.append((f"both_quadrant_{k+1}", np.flatnonzero((~is_te_c) & (~is_te_d)), np.flatnonzero(is_te_c & is_te_d)))

    chem_bits = (data.drug_features[:, :256] > 0.5).astype(np.float64)
    dists = np.nan_to_num(pdist(chem_bits, metric="jaccard"), nan=1.0)
    drug_clusters = fcluster(linkage(dists, method="average"), t=0.65, criterion="distance")
    chem_folds = [(f"chem_cluster_fold_{i+1}", tr, te) for i, (tr, te) in enumerate(GroupKFold(n_splits=3).split(all_idx, groups=drug_clusters[d_idx]))]

    ann = annotation_catalogue()
    cell_lineages = np.array([str(ann.get(cid, {}).get("cancer_lineage", "Unknown")) for cid in data.cell_ids])
    lineage_folds = [(f"lineage_fold_{i+1}", tr, te) for i, (tr, te) in enumerate(GroupKFold(n_splits=3).split(all_idx, groups=cell_lineages[c_idx]))]

    print(f"[X6] Running 5 inductive 3-fold cold-start regimes (15 folds total, Morgan Tanimoto clusters={len(np.unique(drug_clusters))})...", flush=True)

    summary_list = []
    flat_rows = []
    for rname, flist, bmode in (
        ("cell_blind", cell_folds, "drug_mean"),
        ("drug_blind", drug_folds, "cell_mean"),
        ("both_blind", both_folds, "global_mean"),
        ("chemical_cluster_blind", chem_folds, "cell_mean"),
        ("cancer_lineage_blind", lineage_folds, "drug_mean"),
    ):
        res = run_regime(rname, flist, data, X_1031, X_bio_extra_cell, tcr_pairs, bmode)
        summary_list.append(res)
        for m in ("entity_mean_baseline", "catboost_pathdsp_1031", "pathdsp_fnn_1031", "inductive_biovyra_enriched_bio"):
            flat_rows.append({"regime": rname, "model": m, **res[m]})

    flat_df = pd.DataFrame(flat_rows)
    flat_df.to_csv(X6_DIR / "x6_coldstart_summary.csv", index=False)
    meta_out = {
        "strict_inductive_guarantee": "Aux9 and all response-history / Cell-EASE features are strictly DISABLED in all X6 experiments.",
        "cv_protocol": "3-fold GroupKFold covering all 37,732 pairs (and 3 strictly disjoint unseen-drug x unseen-cell quadrants for both_blind).",
        "chemical_cluster_note": f"Agglomerative clustering on 256-bit Morgan fingerprints (Tanimoto distance cutoff 0.65 -> {len(np.unique(drug_clusters))} clusters); exact Bemis-Murcko scaffolds require SMILES/RDKit not supplied in PathDSP binary fingerprint tables.",
        "regimes": summary_list,
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
    }
    (X6_DIR / "x6_summary.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print("\n[X6 COLD-START SUMMARY]\n" + flat_df[["regime", "model", "n", "mae", "rmse", "r2", "pcc", "spearman"]].to_string(index=False), flush=True)
    print(f"\n[X6 DONE in {meta_out['elapsed_seconds']}s]", flush=True)


if __name__ == "__main__":
    main()

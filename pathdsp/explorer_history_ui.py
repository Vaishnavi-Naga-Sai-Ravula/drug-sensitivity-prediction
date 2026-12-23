"""Interactive 48,334-pair Benchmark Explorer & SQLite-Persisted History Hub."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from .auth_store import (
    clear_user_history,
    delete_analysis_record,
    list_analysis_history,
    user_history_summary,
)
from .auth_ui import current_user

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data(max_entries=2, show_spinner="Indexing benchmark pairs and cancer tissue annotations…")
def _build_explorer_table(gdsc_meta: pd.DataFrame, gdsc_y: np.ndarray, ccle_meta: pd.DataFrame | None, ccle_y: np.ndarray | None) -> pd.DataFrame:
    frames = []
    g = gdsc_meta[["drug", "cell"]].copy()
    g["dataset"] = "GDSC"
    g["measured_neglog10_ic50"] = np.asarray(gdsc_y, dtype=float)
    frames.append(g)
    if ccle_meta is not None and ccle_y is not None and len(ccle_meta):
        c = ccle_meta[["drug", "cell"]].copy()
        c["dataset"] = "CCLE"
        c["measured_neglog10_ic50"] = np.asarray(ccle_y, dtype=float)
        frames.append(c)
    df = pd.concat(frames, ignore_index=True)
    df["measured_ic50_uM"] = np.power(10.0, -np.clip(df["measured_neglog10_ic50"], -20, 20))

    ann_path = ROOT / "app_data" / "cell_annotations.csv"
    if ann_path.is_file():
        ann = pd.read_csv(ann_path).fillna("")
        id_col = next((c for c in ("cell_id", "cell", "model_id") if c in ann.columns), ann.columns[0])
        name_col = next((c for c in ("cell_line_name", "name") if c in ann.columns), None)
        lin_col = next((c for c in ("cancer_lineage", "lineage", "tissue") if c in ann.columns), None)
        type_col = next((c for c in ("cancer_type", "primary_disease", "tissue") if c in ann.columns), None)
        sub_col = next((c for c in ("cancer_subtype", "subtype") if c in ann.columns), None)
        code_col = next((c for c in ("oncotree_code",) if c in ann.columns), None)
        keep = [id_col] + list(dict.fromkeys(c for c in (name_col, lin_col, type_col, sub_col, code_col) if c))
        ann_sub = ann[keep].drop_duplicates(subset=[id_col]).copy()
        rename_map = {id_col: "cell"}
        if name_col:
            rename_map[name_col] = "cell_line_name"
        if lin_col:
            rename_map[lin_col] = "cancer_lineage"
        if type_col and type_col != lin_col:
            rename_map[type_col] = "cancer_type"
        if sub_col:
            rename_map[sub_col] = "cancer_subtype"
        if code_col:
            rename_map[code_col] = "oncotree_code"
        ann_sub = ann_sub.rename(columns=rename_map)
        df = df.merge(ann_sub, on="cell", how="left")
    for col in ("cell_line_name", "cancer_lineage", "cancer_type", "cancer_subtype", "oncotree_code"):
        if col not in df.columns:
            df[col] = "—"
        df[col] = df[col].fillna("—").replace({"": "—", "Unavailable": "—"})
    return df


def render_prediction_explorer(get_dataset) -> None:
    """Browse, filter, search, export, and jump straight to Predict from all 48,334 measured GDSC+CCLE pairs."""
    st.title("🧭 Prediction & Benchmark Explorer")
    st.caption(
        "Browse and filter all measured drug–cell pairs across GDSC (37,732) and CCLE (10,602) by drug, cell line, "
        "cancer tissue / lineage (e.g. Skin, Lung, Breast), disease type, or keyword — then launch any pair directly into Predict."
    )
    gdsc = get_dataset("GDSC")
    try:
        ccle = get_dataset("CCLE")
    except Exception:
        ccle = None
    full = _build_explorer_table(
        gdsc.meta,
        gdsc.y,
        ccle.meta if ccle is not None else None,
        ccle.y if ccle is not None else None,
    )

    f1, f2, f3 = st.columns([1.0, 1.4, 1.4])
    src_filter = f1.selectbox("Dataset", ["All", "GDSC", "CCLE"], key="exp_src_filter")
    drugs = ["All drugs"] + sorted(full["drug"].unique().tolist(), key=str.casefold)
    lineages = ["All cancer tissues"] + sorted(
        [t for t in full["cancer_lineage"].unique().tolist() if t and t != "—"], key=str.casefold
    )
    drug_filter = f2.selectbox("Filter by drug", drugs, key="exp_drug_filter")
    lineage_filter = f3.selectbox("Filter by cancer tissue / lineage", lineages, key="exp_lineage_filter")

    g1, g2, g3 = st.columns([1.3, 1.3, 1.6])
    scoped_for_types = full if lineage_filter == "All cancer tissues" else full[full["cancer_lineage"] == lineage_filter]
    tissues = ["All cancer types"] + sorted(
        [t for t in scoped_for_types["cancer_type"].unique().tolist() if t and t != "—"], key=str.casefold
    )
    cells = ["All cell lines"] + sorted(scoped_for_types["cell"].unique().tolist(), key=str.casefold)
    tissue_filter = g1.selectbox("Filter by cancer disease type", tissues, key="exp_tissue_filter")
    cell_filter = g2.selectbox("Filter by cell line", cells, key="exp_cell_filter")
    keyword = g3.text_input(
        "Keyword search (tissue, disease, subtype, cell, drug)",
        placeholder="e.g. skin, melanoma, lung, breast, AML, Afatinib…",
        key="exp_keyword",
    ).strip()

    filtered = full
    if src_filter != "All":
        filtered = filtered[filtered["dataset"] == src_filter]
    if drug_filter != "All drugs":
        filtered = filtered[filtered["drug"] == drug_filter]
    if lineage_filter != "All cancer tissues":
        filtered = filtered[filtered["cancer_lineage"] == lineage_filter]
    if cell_filter != "All cell lines":
        filtered = filtered[filtered["cell"] == cell_filter]
    if tissue_filter != "All cancer types":
        filtered = filtered[filtered["cancer_type"] == tissue_filter]
    if keyword:
        tokens = [tok for tok in keyword.casefold().split() if tok]
        blob = (
            filtered[["drug", "cell", "cell_line_name", "cancer_lineage", "cancer_type", "cancer_subtype", "oncotree_code"]]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .str.casefold()
        )
        mask = pd.Series(True, index=filtered.index)
        for tok in tokens:
            mask &= blob.str.contains(tok, regex=False)
        filtered = filtered[mask]

    p1, p2, p3 = st.columns([1.2, 1.2, 2.2], vertical_alignment="bottom")
    page_size = p1.selectbox("Rows per page", [25, 50, 100], index=1, key="exp_page_size")
    total_rows = len(filtered)
    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    page_num = int(p2.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="exp_page_num"))
    start = (page_num - 1) * page_size
    page_df = filtered.iloc[start : start + page_size]

    p3.download_button(
        f"Download filtered records ({total_rows:,} rows · CSV)",
        filtered.head(10000).to_csv(index=False),
        "biovyra_explorer_filtered.csv",
        "text/csv",
        key="exp_download_csv",
        use_container_width=True,
    )

    st.caption(
        f"Showing **{len(page_df):,}** of **{total_rows:,}** matching records (Page {page_num} of {total_pages}) "
        f"out of {len(full):,} total benchmark pairs."
    )

    if page_df.empty:
        st.info("No drug–cell pairs match your active filters. Try clearing one or more filters.")
        return

    st.dataframe(
        page_df[["dataset", "drug", "cell", "cell_line_name", "cancer_lineage", "cancer_type", "measured_neglog10_ic50", "measured_ic50_uM"]].rename(
            columns={
                "dataset": "Dataset",
                "drug": "Drug",
                "cell": "Cell Line ID",
                "cell_line_name": "Cell Name",
                "cancer_lineage": "Tissue / Lineage",
                "cancer_type": "Cancer / Disease Type",
                "measured_neglog10_ic50": "Measured −log10(IC50)",
                "measured_ic50_uM": "Measured IC50 (µM*)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    # One-click launch into Predict
    st.markdown("#### ⚡ Quick Analyze in Prediction Lab")
    pair_labels = [
        f"{row.drug}  ×  {row.cell}  ({row.cancer_lineage} · {row.cancer_type} · {row.dataset})"
        for row in page_df.itertuples(index=False)
    ]
    a1, a2 = st.columns([3.2, 1.2], vertical_alignment="bottom")
    chosen_idx = a1.selectbox("Select a pair from this page to analyze", range(len(pair_labels)), format_func=pair_labels.__getitem__, key="exp_launch_idx")
    chosen_row = page_df.iloc[int(chosen_idx)]

    def _jump_to_predict() -> None:
        st.session_state["predict_all_drug_search"] = ""
        st.session_state["predict_all_cell_search"] = ""
        st.session_state["predict_all_cell_lineage"] = "All cancer tissues"
        st.session_state["predict_catalogue_drug"] = str(chosen_row["drug"])
        st.session_state["predict_catalogue_cell"] = str(chosen_row["cell"])
        st.session_state["navigation"] = "Predict"

    a2.button("Analyze in Predict →", type="primary", on_click=_jump_to_predict, key="exp_launch_btn", use_container_width=True)


def render_history_hub() -> None:
    """Database-persisted Personalized Prediction, Ranking & Comparison History Hub."""
    user = current_user()
    st.title("🗂️ Personalized Results & History")
    st.caption(
        f"Database-persisted research log for **{user['full_name']}** (`{user['email']}`). "
        "All predictions, rankings, and comparisons survive page reloads and restarts."
    )
    summary = user_history_summary(user["email"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Saved Records", f"{summary['total_saved']:,}")
    k2.metric("Single Predictions", f"{summary['single_predictions']:,}")
    k3.metric("Rankings & Comparisons", f"{summary['rankings'] + summary['comparisons']:,}")
    k4.metric("Mean −log₁₀(IC50)", "—" if summary["mean_score"] is None else f"{summary['mean_score']:+.3f}")

    h1, h2, h3 = st.columns(3)
    h1.info(f"**Most Sensitive Saved:** {summary['most_sensitive'] or 'Run a prediction to populate'}")
    h2.info(f"**Most Resistant Saved:** {summary['most_resistant'] or 'Run a prediction to populate'}")
    h3.info(f"**Latest Activity:** {summary['latest_type']} ({summary['latest_band']})")

    tab_all, tab_pred, tab_rank, tab_comp = st.tabs(
        [
            f"All Results ({summary['total_saved']})",
            f"Predictions ({summary['single_predictions']})",
            f"Rankings ({summary['rankings']})",
            f"Comparisons ({summary['comparisons']})",
        ]
    )

    for tab, cat_name in (
        (tab_all, "All"),
        (tab_pred, "Predictions"),
        (tab_rank, "Rankings"),
        (tab_comp, "Comparisons"),
    ):
        with tab:
            df = list_analysis_history(user["email"], category=cat_name, limit=250)
            if df.empty:
                st.caption(f"No saved {cat_name.lower()} yet. Run analyses in Predict to log them automatically.")
                continue
            show_cols = [
                "id",
                "created_at_utc",
                "analysis_type",
                "dataset",
                "target_label",
                "details",
                "key_score",
                "predicted_ic50_uM",
                "uncertainty_interval",
                "mc_stability",
                "sensitivity_band",
            ]
            st.dataframe(
                df[show_cols].rename(
                    columns={
                        "id": "ID",
                        "created_at_utc": "Timestamp (UTC)",
                        "analysis_type": "Type",
                        "dataset": "Source",
                        "target_label": "Target / Compound",
                        "details": "Details",
                        "key_score": "Key −log10(IC50)",
                        "predicted_ic50_uM": "IC50 (µM*)",
                        "uncertainty_interval": "Approx. 95% Spread",
                        "mc_stability": "MC Stability",
                        "sensitivity_band": "Sensitivity Band",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            c1, c2, c3 = st.columns([1.6, 1.6, 1.2], vertical_alignment="bottom")
            c1.download_button(
                f"Export {cat_name} (CSV)",
                df.drop(columns=["payload_json"], errors="ignore").to_csv(index=False),
                f"biovyra_history_{cat_name.lower()}.csv",
                "text/csv",
                key=f"hist_dl_{cat_name}",
                use_container_width=True,
            )
            id_labels = {int(r.id): f"#{int(r.id)} · {r.target_label}" for r in df.itertuples(index=False)}
            del_id = c2.selectbox(
                "Remove a record by ID",
                df["id"].tolist(),
                format_func=lambda rid, mapping=id_labels: mapping.get(int(rid), f"#{rid}"),
                key=f"hist_del_sel_{cat_name}",
            )
            if c3.button("Delete Selected", key=f"hist_del_btn_{cat_name}", use_container_width=True):
                delete_analysis_record(user["email"], int(del_id))
                st.rerun()

    st.markdown("---")
    if summary["total_saved"] > 0:
        if st.button("Clear All Saved History for This Account", key="hist_clear_all"):
            clear_user_history(user["email"])
            st.rerun()

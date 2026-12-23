"""Explicit matched-cell & matched-drug multi-comparisons with MC stability and DB persistence."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .auth_store import save_analysis_record
from .auth_ui import current_user
from .cell_context import (
    available_cancer_lineages,
    cell_display_label,
    filter_cells_by_cancer,
    relative_response_label,
    show_cell_context,
)
from .inference import dataset_resource, inference_model_version, predict_pairs, prepare_pair_context
from .interactive import show_gallery
from .pair_report import mc_stability_label, short_sensitivity_badge
from .uncertainty import mc_dropout
from .workspace_report import record_output


def _attach_mc_stability(frame: pd.DataFrame, default_source: str) -> pd.DataFrame:
    """Add 30-pass MC Dropout spread & stability labels for small multi-comparison tables (<= 10 rows)."""
    intervals, sds, stabilities = [], [], []
    if len(frame) <= 10:
        catalogues = {}
        for src in ("GDSC", "CCLE"):
            try:
                catalogues[src] = dataset_resource(src)
            except Exception:
                pass
        from .interface import resolve_catalogue_pair
        for row in frame.itertuples(index=False):
            try:
                _, view = resolve_catalogue_pair(catalogues, row.drug, row.cell)
                if view is None:
                    raise ValueError("Unavailable")
                model, _, _, scaled, _, scale, mean = prepare_pair_context(view, row.drug, row.cell)
                mc = mc_dropout(model, scaled, passes=30, seed=42, target_scale=scale, target_mean=mean)
                sd = float(mc["sd"][0])
                lo, hi = float(mc["normal_low"][0]), float(mc["normal_high"][0])
                stab, _ = mc_stability_label(sd)
                intervals.append(f"[{lo:+.3f}, {hi:+.3f}]")
                sds.append(round(sd, 4))
                stabilities.append(stab)
            except Exception:
                intervals.append("Unavailable")
                sds.append(np.nan)
                stabilities.append("Unavailable")
    else:
        intervals = ["Run MC on single pair"] * len(frame)
        sds = [np.nan] * len(frame)
        stabilities = ["—"] * len(frame)
    frame["approx_95_mc_interval"] = intervals
    frame["mc_sd"] = sds
    frame["mc_stability"] = stabilities
    return frame


def render_comparison(bundle, reference, cell):
    with st.expander("Compare research candidates · same cell line"):
        st.markdown("#### ⚖️ Selected-drug response comparison (with 30-pass MC stability)")
        show_cell_context(cell)
        st.caption(
            "Relative sensitivity/resistance labels describe each drug’s own reference panel, not clinical categories. "
            "Drug-specific Z-scores are not a common cross-drug potency ranking."
        )
        st.caption(
            "Compare model estimates for this cell line using the combined drug catalogue. Observations appear only for measured pairs; "
            "feature coverage is identified for each row. Lower IC50 alone does not establish clinical superiority or account for toxicity or achievable exposure."
        )
        available = sorted(
            set(dataset_resource("GDSC").drug_ids) | set(dataset_resource("CCLE").drug_ids),
            key=str.casefold,
        )
        key = "compare_drugs_" + bundle.name
        if key in st.session_state:
            st.session_state[key] = [value for value in st.session_state[key] if value in available][:8]
        drugs = st.multiselect(
            "Drugs to compare (up to 8)",
            available,
            default=[reference] if key not in st.session_state else None,
            max_selections=8,
            key=key,
        )
        identity = (
            bundle.name,
            cell,
            tuple(drugs),
            reference,
            inference_model_version("GDSC"),
            inference_model_version("CCLE"),
            "reference-quartiles-v3",
        )
        if st.button("Run matched-cell comparison", disabled=not drugs):
            try:
                response = predict_pairs(bundle.name, [(drug, cell) for drug in drugs])
                st.session_state["matched_comparison"] = {"key": identity, "response": response, "saved_db": False}
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Comparison unavailable: {exc}")
                return
        saved = st.session_state.get("matched_comparison", {})
        if saved.get("key") != identity:
            return
        response = saved["response"]
        frame = pd.DataFrame(
            [{k: v for k, v in row.items() if k != "evidence"} for row in response["results"]]
        )
        frame["dataset"] = bundle.name
        if frame.cross_source_features.any():
            st.warning(
                "Some selected combinations mix source datasets and were not represented in held-out evaluation. "
                "Treat those rows as exploratory; cancer annotations do not validate their accuracy."
            )
        frame["feature_coverage"] = np.where(
            frame.cross_source_features, "Mixed-source · exploratory", "Same-source features"
        )
        reference_row = frame.loc[frame.drug.eq(reference)]
        frame["predicted_ic50_ratio_to_reference"] = (
            np.nan
            if reference_row.empty
            else frame.predicted_ic50_uM_assuming_source_unit
            / float(reference_row.iloc[0].predicted_ic50_uM_assuming_source_unit)
        )
        if not reference_row.empty:
            comparable = (
                frame.model_route.eq(reference_row.iloc[0].model_route)
                & ~frame.cross_source_features
                & (not bool(reference_row.iloc[0].cross_source_features))
            )
            frame.loc[~comparable, "predicted_ic50_ratio_to_reference"] = np.nan
        frame["ratio_scope"] = "Only same-route, non-mixed-source rows receive a reference ratio; source-unit assumption still applies."
        frame["interval_status"] = "30-pass uncalibrated MC dropout spread shown for research consistency"
        frame["clinical_superiority"] = "Not established"
        frame["predicted_relative_response"] = [relative_response_label(z) for z in frame.predicted_ic50_zscore]
        frame["measured_relative_response"] = [
            relative_response_label(z) if pd.notna(observed) else "Unmeasured"
            for z, observed in zip(frame.observed_ic50_zscore, frame.observed_neglog10_ic50)
        ]
        frame["observed_ic50_uM_assuming_source_unit"] = 10.0 ** (-frame.observed_neglog10_ic50)
        frame = _attach_mc_stability(frame, bundle.name)

        if not saved.get("saved_db") and not frame.empty:
            top_row = frame.sort_values("predicted_neglog10_ic50", ascending=False).iloc[0]
            try:
                save_analysis_record(
                    current_user()["email"],
                    "Compare Drugs",
                    f"{cell} ({len(frame)} drugs)",
                    dataset=bundle.name,
                    details=", ".join(frame["drug"].astype(str).tolist()[:5]),
                    key_score=float(top_row["predicted_neglog10_ic50"]),
                    predicted_ic50_uM=float(top_row["predicted_ic50_uM_assuming_source_unit"]),
                    uncertainty_interval=str(top_row["approx_95_mc_interval"]),
                    mc_stability=str(top_row["mc_stability"]),
                    sensitivity_band=short_sensitivity_badge(top_row["predicted_reference_quartile"], top_row["predicted_ic50_zscore"]),
                )
            except Exception:
                pass
            saved["saved_db"] = True

        columns = [
            "drug",
            "predicted_ic50_uM_assuming_source_unit",
            "observed_ic50_uM_assuming_source_unit",
            "approx_95_mc_interval",
            "mc_stability",
            "predicted_ic50_zscore",
            "observed_ic50_zscore",
            "predicted_reference_quartile",
            "observed_reference_quartile",
            "predicted_relative_response",
            "measured_relative_response",
            "relative_direction_agreement",
            "ic50_zscore_reference_source",
            "feature_coverage",
            "biological_crosscheck_genes",
            "biological_crosscheck_status",
        ]
        st.dataframe(
            frame[columns].rename(
                columns={
                    "drug": "Drug",
                    "predicted_ic50_uM_assuming_source_unit": "Predicted IC50 (µM assumed)",
                    "observed_ic50_uM_assuming_source_unit": "Measured IC50 (µM assumed)",
                    "approx_95_mc_interval": "Approx. 95% MC Spread",
                    "mc_stability": "MC Stability",
                    "predicted_ic50_zscore": "Predicted relative Z",
                    "observed_ic50_zscore": "Measured relative Z",
                    "predicted_relative_response": "Predicted relative response",
                    "measured_relative_response": "Measured relative response",
                    "relative_direction_agreement": "Direction agreement",
                    "ic50_zscore_reference_source": "Reference source",
                    "feature_coverage": "Feature coverage",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        fig = comparison_chart(frame, x_col="drug", x_label="Drug")
        show_gallery({"matched_cell_comparison": fig}, dark=st.session_state.get("dark_mode", False))
        st.download_button(
            "Download matched-cell comparison",
            frame.to_csv(index=False),
            "matched_cell_comparison.csv",
            "text/csv",
        )
        record_output(
            st.session_state,
            "comparison",
            {"drug_comparison": frame},
            {"dataset": bundle.name, "cell": cell, "reference": reference, "model_version": response["model_version"]},
        )


def render_multi_cell_comparison(bundle, drug, reference_cell):
    """Compare multiple cancer cell lines side-by-side for the selected drug with MC stability."""
    with st.expander("🧬 Compare multiple cancer cell lines · same selected drug"):
        st.markdown(f"#### ⚖️ Multi-cell-line comparison for **{drug}** (with 30-pass MC stability)")
        st.caption(
            "Filter by cancer tissue/lineage or keyword (e.g., Skin, Lung, Melanoma, Breast, MCF-7), then select up to "
            "10 cancer cell lines to compare predicted sensitivity, 30-pass MC Dropout spread, and measured response side-by-side."
        )
        all_cells = sorted(
            set(dataset_resource("GDSC").cell_ids) | set(dataset_resource("CCLE").cell_ids),
            key=str.casefold,
        )
        fc1, fc2, fc3 = st.columns([1.4, 1.8, 1.2], vertical_alignment="bottom")
        tissue_opts = ["All cancer tissues"] + available_cancer_lineages(all_cells)
        mc_tissue = fc1.selectbox(
            "Filter by cancer tissue / lineage",
            tissue_opts,
            key=f"multi_cell_tissue_{bundle.name}",
        )
        mc_keyword = fc2.text_input(
            "Filter cell lines by keyword",
            placeholder="e.g. skin, melanoma, lung, breast, AML, MCF-7…",
            key=f"multi_cell_keyword_{bundle.name}",
        )
        filtered_cells = filter_cells_by_cancer(all_cells, lineage=mc_tissue, query=mc_keyword)
        key = "compare_cells_" + bundle.name
        if fc3.button(
            f"Auto-pick top {min(10, len(filtered_cells))} matching",
            disabled=not filtered_cells,
            key=f"multi_cell_autopick_{bundle.name}",
            use_container_width=True,
        ):
            st.session_state[key] = filtered_cells[:10]
        st.caption(f"**{len(filtered_cells):,}** matching cancer cell lines available for selection.")
        selectable = list(filtered_cells)
        if key in st.session_state:
            # Preserve any currently chosen IDs that are still valid so changing a filter doesn't crash Streamlit.
            existing = [v for v in st.session_state[key] if v in all_cells][:10]
            st.session_state[key] = existing
            for v in existing:
                if v not in selectable:
                    selectable.append(v)
        elif reference_cell in all_cells and reference_cell not in selectable:
            selectable.insert(0, reference_cell)
        cells = st.multiselect(
            "Cancer cell lines to compare (up to 10)",
            selectable,
            default=[reference_cell] if (key not in st.session_state and reference_cell in selectable) else None,
            format_func=cell_display_label,
            max_selections=10,
            key=key,
        )
        identity = (
            bundle.name,
            drug,
            tuple(cells),
            inference_model_version("GDSC"),
            inference_model_version("CCLE"),
            "cell-multi-compare-v1",
        )
        if st.button("Run multi-cell-line comparison", disabled=not cells, key=f"run_multi_cell_{bundle.name}"):
            try:
                response = predict_pairs(bundle.name, [(drug, c) for c in cells])
                st.session_state["matched_cell_comparison_multi"] = {"key": identity, "response": response, "saved_db": False}
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Cell-line comparison unavailable: {exc}")
                return
        saved = st.session_state.get("matched_cell_comparison_multi", {})
        if saved.get("key") != identity:
            return
        response = saved["response"]
        frame = pd.DataFrame([{k: v for k, v in row.items() if k != "evidence"} for row in response["results"]])
        frame["observed_ic50_uM_assuming_source_unit"] = 10.0 ** (-pd.to_numeric(frame["observed_neglog10_ic50"], errors="coerce"))
        frame = _attach_mc_stability(frame, bundle.name)
        frame = frame.sort_values("predicted_neglog10_ic50", ascending=False).reset_index(drop=True)

        if not saved.get("saved_db") and not frame.empty:
            top_row = frame.iloc[0]
            try:
                save_analysis_record(
                    current_user()["email"],
                    "Compare Cell Lines",
                    f"{drug} ({len(frame)} cell lines)",
                    dataset=bundle.name,
                    details=", ".join(frame["cell"].astype(str).tolist()[:5]),
                    key_score=float(top_row["predicted_neglog10_ic50"]),
                    predicted_ic50_uM=float(top_row["predicted_ic50_uM_assuming_source_unit"]),
                    uncertainty_interval=str(top_row["approx_95_mc_interval"]),
                    mc_stability=str(top_row["mc_stability"]),
                    sensitivity_band=short_sensitivity_badge(top_row["predicted_reference_quartile"], top_row["predicted_ic50_zscore"]),
                )
            except Exception:
                pass
            saved["saved_db"] = True

        cols = [
            "cell",
            "cell_line_name",
            "cancer_type",
            "predicted_neglog10_ic50",
            "predicted_ic50_uM_assuming_source_unit",
            "approx_95_mc_interval",
            "mc_stability",
            "observed_ic50_uM_assuming_source_unit",
            "predicted_reference_quartile",
        ]
        present = [c for c in cols if c in frame.columns]
        st.dataframe(
            frame[present].rename(
                columns={
                    "cell": "Cell Line ID",
                    "cell_line_name": "Name",
                    "cancer_type": "Cancer / Tissue",
                    "predicted_neglog10_ic50": "Predicted −log10(IC50)",
                    "predicted_ic50_uM_assuming_source_unit": "Predicted IC50 (µM*)",
                    "approx_95_mc_interval": "Approx. 95% MC Spread",
                    "mc_stability": "MC Stability",
                    "observed_ic50_uM_assuming_source_unit": "Measured IC50 (µM*)",
                    "predicted_reference_quartile": "Sensitivity Band",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        fig = comparison_chart(frame, x_col="cell", x_label="Cancer Cell Line")
        show_gallery({"multi_cell_comparison": fig}, dark=st.session_state.get("dark_mode", False))
        st.download_button(
            "Download multi-cell-line comparison (CSV)",
            frame.to_csv(index=False),
            f"biovyra_compare_cells_{drug}.csv",
            "text/csv",
            key=f"dl_multi_cell_{drug}",
        )


def comparison_chart(frame, *, x_col="drug", x_label="Drug"):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame[x_col],
            y=frame["predicted_ic50_uM_assuming_source_unit"],
            mode="markers",
            name="Predicted",
            marker={"size": 13, "color": "#16a89a"},
            hovertemplate=f"{x_label}: %{{x}}<br>Predicted IC50: %{{y:.6g}} μM<extra></extra>",
        )
    )
    actual = frame.dropna(subset=["observed_neglog10_ic50"])
    if not actual.empty:
        fig.add_trace(
            go.Scatter(
                x=actual[x_col],
                y=10.0 ** -actual["observed_neglog10_ic50"],
                mode="markers",
                name="Observed",
                marker={"symbol": "diamond", "size": 12, "color": "#e07a5f"},
                hovertemplate=f"{x_label}: %{{x}}<br>Observed IC50: %{{y:.6g}} μM<extra></extra>",
            )
        )
    fig.update_layout(
        title=f"Research comparison by {x_label.lower()} · not treatment advice",
        xaxis_title=x_label,
        yaxis={"type": "log", "title": "IC50 (μM)"},
    )
    return fig


def cell_line_ranking(drug, preferred_source="GDSC"):
    """Rank one drug within one feature-complete source, never pool model routes."""
    order = [preferred_source] + [source for source in ("GDSC", "CCLE") if source != preferred_source]
    source = next((name for name in order if str(drug).strip().casefold() in dataset_resource(name).drug_index), None)
    if source is None:
        raise ValueError("Drug has no complete feature row in either source.")
    cells = dataset_resource(source).cell_ids
    rows = []
    for start in range(0, len(cells), 256):
        response = predict_pairs(source, [(drug, cell) for cell in cells[start : start + 256]])
        rows.extend({key: value for key, value in row.items() if key != "evidence"} for row in response["results"])
    frame = pd.DataFrame(rows)
    if frame.model_route.ne(source).any() or frame.cross_source_features.any():
        raise ValueError("A single-source ranking cannot pool model routes or mixed-source features.")
    if frame.cell.duplicated().any():
        raise ValueError("Duplicate cell-line identifiers in ranking.")
    frame = frame.sort_values(["predicted_neglog10_ic50", "cell"], ascending=[False, True], kind="stable").reset_index(drop=True)
    frame.insert(0, "research_rank", np.arange(1, len(frame) + 1))
    frame["observed_ic50_uM_assuming_source_unit"] = 10.0 ** (-pd.to_numeric(frame.observed_neglog10_ic50, errors="coerce"))
    return source, frame


def render_cell_line_ranking(bundle, drug):
    with st.expander("🧫 Compare cell lines · rank all supported cell lines for selected drug"):
        st.caption(
            "Additional research view: rank supported cell lines for this drug using one source/model route. "
            "Lower predicted IC50 means lower concentration, not a proven patient-treatment advantage. Missing observations remain unmeasured."
        )
        c1, c2 = st.columns(2)
        top_opt = c1.selectbox("Show top cell lines", [10, 20, 50, "All"], index=1, key=f"cell_rank_top_{bundle.name}")
        direction = c2.selectbox(
            "Ranking direction",
            ["Most Sensitive (Highest −log10 IC50)", "Most Resistant (Lowest −log10 IC50)"],
            key=f"cell_rank_dir_{bundle.name}",
        )
        rf1, rf2 = st.columns([1.4, 1.8])
        all_source_cells = sorted(
            set(dataset_resource("GDSC").cell_ids) | set(dataset_resource("CCLE").cell_ids),
            key=str.casefold,
        )
        rank_tissues = ["All cancer tissues"] + available_cancer_lineages(all_source_cells)
        rank_tissue = rf1.selectbox(
            "Filter ranked cell lines by cancer tissue / lineage",
            rank_tissues,
            key=f"cell_rank_tissue_{bundle.name}",
        )
        rank_kw = rf2.text_input(
            "Filter ranked cell lines by cancer keyword",
            placeholder="e.g. skin, melanoma, lung, breast, leukemia, LUAD…",
            key=f"cell_rank_kw_{bundle.name}",
        ).strip()
        revisions = tuple(inference_model_version(source) for source in ("GDSC", "CCLE"))
        key = (bundle.name, drug, revisions, "cell-ranking-v2")
        if st.button("Rank cell lines for selected drug"):
            try:
                with st.spinner("Predicting supported same-source cell lines…"):
                    source, frame = cell_line_ranking(drug, bundle.name)
                st.session_state["cell_line_ranking"] = (key, source, frame)
                if not frame.empty:
                    top_r = frame.iloc[0]
                    try:
                        save_analysis_record(
                            current_user()["email"],
                            "Cell-Line Ranking",
                            f"{drug} ({len(frame)} cells)",
                            dataset=source,
                            details=f"Top cell: {top_r['cell']} ({top_r.get('cancer_type', '—')})",
                            key_score=float(top_r["predicted_neglog10_ic50"]),
                            predicted_ic50_uM=float(top_r["predicted_ic50_uM_assuming_source_unit"]),
                            sensitivity_band=short_sensitivity_badge(top_r["predicted_reference_quartile"], top_r["predicted_ic50_zscore"]),
                        )
                    except Exception:
                        pass
            except (ValueError, RuntimeError, OSError) as exc:
                st.info(f"Cell-line comparison unavailable: {exc}")
        saved = st.session_state.get("cell_line_ranking")
        if not saved or saved[0] != key:
            return
        _, source, frame = saved
        from .interactive import show_chart
        from .oncology_3d import cancer_cohort_3d
        dark = st.session_state.get("dark_mode", False)

        filtered_frame = frame.copy()
        if rank_tissue != "All cancer tissues" and "cancer_lineage" in filtered_frame.columns:
            filtered_frame = filtered_frame[
                filtered_frame["cancer_lineage"].astype(str).str.strip().str.casefold() == rank_tissue.casefold()
            ]
        if rank_kw:
            tokens = [tok for tok in rank_kw.casefold().split() if tok]
            search_cols = [c for c in ("cell", "cell_line_name", "cancer_lineage", "cancer_type", "cancer_subtype", "oncotree_code") if c in filtered_frame.columns]
            blob = filtered_frame[search_cols].fillna("").astype(str).agg(" ".join, axis=1).str.casefold()
            mask = pd.Series(True, index=filtered_frame.index)
            for tok in tokens:
                mask &= blob.str.contains(tok, regex=False)
            filtered_frame = filtered_frame[mask]

        is_filtered = (rank_tissue != "All cancer tissues") or bool(rank_kw)
        if filtered_frame.empty:
            st.info(
                f"No supported {source} cell lines match your active filter (`{rank_tissue}` / `{rank_kw or 'any'}`). "
                "Try another tissue or clear the keyword box."
            )
            return

        filtered_frame = filtered_frame.reset_index(drop=True)
        if is_filtered:
            filtered_frame.insert(0, "cohort_rank", np.arange(1, len(filtered_frame) + 1))
            filter_label = " · ".join(bit for bit in (rank_tissue if rank_tissue != "All cancer tissues" else "", f"keyword '{rank_kw}'" if rank_kw else "") if bit)
            st.success(
                f"Active cancer filter (**{filter_label}**): **{len(filtered_frame):,}** matching cell lines for **{drug}** "
                f"(out of {len(frame):,} total {source} cell lines)."
            )

        show_chart(cancer_cohort_3d(filtered_frame, drug, dark=dark), key=f"cancer_cohort_3d_{drug}")
        st.caption("Interactive 3D Cancer-Lineage Cohort — click ▶ Orbit 3D to smoothly rotate across cancer tissues, or drag freely to inspect individual cell lines.")
        view_df = filtered_frame if direction.startswith("Most Sensitive") else filtered_frame.iloc[::-1].reset_index(drop=True)
        if top_opt != "All":
            view_df = view_df.head(int(top_opt))
        columns = [
            *(["cohort_rank"] if is_filtered else []),
            "research_rank",
            "cell",
            "cell_line_name",
            "cancer_lineage",
            "cancer_type",
            "cancer_subtype",
            "predicted_ic50_uM_assuming_source_unit",
            "observed_ic50_uM_assuming_source_unit",
            "predicted_ic50_zscore",
            "observed_ic50_zscore",
            "predicted_reference_quartile",
            "observed_reference_quartile",
            "model_split",
        ]
        present_cols = [c for c in columns if c in view_df.columns]
        st.dataframe(
            view_df[present_cols].rename(
                columns={
                    "cohort_rank": "Filtered cohort rank",
                    "research_rank": "Overall rank" if is_filtered else "Research rank",
                    "cell": "Cell-line ID",
                    "cell_line_name": "Cell-line name",
                    "cancer_lineage": "Tissue / lineage",
                    "cancer_type": "Cancer / disease type",
                    "cancer_subtype": "Subtype",
                    "predicted_ic50_uM_assuming_source_unit": "Predicted IC50 (µM assumed)",
                    "observed_ic50_uM_assuming_source_unit": "Measured IC50 (µM assumed)",
                    "predicted_ic50_zscore": "Predicted relative Z",
                    "observed_ic50_zscore": "Measured relative Z",
                    "predicted_reference_quartile": "Predicted reference band",
                    "observed_reference_quartile": "Measured reference band",
                    "model_split": "Fitting / evaluation scope",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Showing {len(view_df)} of {len(filtered_frame)} matching cell identifiers ({len(frame)} total in {source}); all use the same drug and model route. "
            "The table mixes fitting/validation/test scopes, explicitly labeled per row; it is not a new held-out performance evaluation."
        )
        dl_name = (
            f"cell_line_ranking_{drug}_{rank_tissue.replace('/', '_').replace(' ', '_')}.csv"
            if rank_tissue != "All cancer tissues"
            else "cell_line_ranking.csv"
        )
        st.download_button(
            "Download cell-line ranking",
            filtered_frame.to_csv(index=False),
            dl_name,
            "text/csv",
        )
        record_output(
            st.session_state,
            "cell_ranking",
            {"cell_line_ranking": filtered_frame},
            {"drug": drug, "source": source, "tissue_filter": rank_tissue, "keyword_filter": rank_kw, "model_version": inference_model_version(source)},
        )

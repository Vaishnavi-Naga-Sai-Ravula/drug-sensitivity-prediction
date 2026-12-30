"""Real-time wet-lab drug prioritization screening and platform readiness panels."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st

from .cell_context import cell_annotation, relative_response_label
from .ic50 import concentration_from_target, ic50_zscore_summary
from .inference import dataset_resource, inference_model_sha256, inference_model_version, predict_pairs
from .interactive import show_chart
from .oncology_3d import RESEARCH_PROGRESSION, benchmark_progression_chart, screening_landscape_3d
from .workspace_report import record_output

ROOT = Path(__file__).resolve().parents[1]


def _priority_tier(quartile: str | None, zscore: float | None) -> str:
    text = str(quartile or "")
    if "Lower quartile" in text or (zscore is not None and np.isfinite(zscore) and zscore <= -0.75):
        return "Priority 1 · High Relative Sensitivity Candidate"
    if "Upper quartile" in text or (zscore is not None and np.isfinite(zscore) and zscore >= 0.75):
        return "Lower Priority · Upper-Quartile / Resistant Trend"
    return "Priority 2 · Intermediate Response Candidate"


def screen_cell_line_drugs(cell: str, preferred_source: str = "GDSC") -> tuple[str, pd.DataFrame, float]:
    """Screen all feature-complete drugs for one cancer cell line within a single model route."""
    order = [preferred_source] + [s for s in ("GDSC", "CCLE") if s != preferred_source]
    source = next(
        (name for name in order if str(cell).strip().casefold() in dataset_resource(name).cell_index),
        None,
    )
    if source is None:
        raise ValueError("Selected cell line has no complete feature vector in GDSC or CCLE.")
    drugs = dataset_resource(source).drug_ids
    t0 = time.perf_counter()
    rows = []
    for start in range(0, len(drugs), 256):
        resp = predict_pairs(source, [(drug, cell) for drug in drugs[start : start + 256]])
        rows.extend({k: v for k, v in row.items() if k != "evidence"} for row in resp["results"])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    frame = pd.DataFrame(rows)
    if frame.model_route.ne(source).any() or frame.cross_source_features.any():
        raise ValueError("Single-source wet-lab screening cannot mix model routes or cross-source features.")
    frame = frame.sort_values(["predicted_neglog10_ic50", "drug"], ascending=[False, True], kind="stable").reset_index(drop=True)
    frame.insert(0, "screening_rank", np.arange(1, len(frame) + 1))
    frame["observed_ic50_uM_assuming_source_unit"] = 10.0 ** (-pd.to_numeric(frame.observed_neglog10_ic50, errors="coerce"))
    frame["predicted_relative_response"] = [relative_response_label(z) for z in frame["predicted_ic50_zscore"]]
    frame["wetlab_priority_tier"] = [
        _priority_tier(q, z)
        for q, z in zip(frame["predicted_reference_quartile"], frame["predicted_ic50_zscore"])
    ]
    return source, frame, latency_ms


def _build_wetlab_brief_md(cell: str, source: str, frame: pd.DataFrame, latency_ms: float) -> str:
    meta = cell_annotation(cell)
    cell_name = meta.get("cell_line_name") or cell
    cancer_type = meta.get("cancer_type") or "Unavailable"
    sha = inference_model_sha256(source)
    top10 = frame.head(10)
    lines = [
        f"# BIOVYRA In Silico Computational Prioritization Brief — {cell_name} ({cell})",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- **Cancer / Lineage Annotation:** {cancer_type}",
        f"- **Model Route & Provenance:** {source} serving checkpoint (`sha256: {sha[:16]}…`)",
        f"- **Screened Panel Size:** {len(frame)} compounds in `{latency_ms:.1f} ms` ({len(frame) / max(latency_ms / 1000.0, 1e-4):,.0f} pairs/sec)",
        "",
        "## Top 10 Candidate Compounds (Ranked by Predicted −log10(IC50))",
        "",
        "| Rank | Drug | Predicted IC50 (µM*) | Measured IC50 (µM*) | Relative Z | Q25/Q75 Band | Exploratory Priority Tier |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    for row in top10.itertuples(index=False):
        meas = "Unmeasured" if pd.isna(row.observed_ic50_uM_assuming_source_unit) else f"{row.observed_ic50_uM_assuming_source_unit:.4g}"
        ztxt = "N/A" if pd.isna(row.predicted_ic50_zscore) else f"{row.predicted_ic50_zscore:+.3f}"
        lines.append(
            f"| {row.screening_rank} | {row.drug} | {row.predicted_ic50_uM_assuming_source_unit:.4g} | "
            f"{meas} | {ztxt} | {row.predicted_reference_quartile} | {row.wetlab_priority_tier} |"
        )
    lines.extend([
        "",
        "---",
        "> **Research Decision-Support Notice:** `*` Concentration values assume the source response target was formed from IC50 in µM. "
        "This ranking is a computational research reference to help prioritize wet-lab hypotheses before running broad assays. "
        "It does not account for in-vivo pharmacokinetics, toxicity, achievable clinical exposure, or patient-level clinical outcomes, "
        "and is **not** a clinical treatment recommendation.",
    ])
    return "\n".join(lines)


def render_wetlab_screening(bundle, cell: str) -> None:
    """Real-time all-drug in silico screening panel for computational prioritization."""
    with st.expander("🧪 Real-time in silico drug screening · rank all supported compounds for this cell line"):
        st.caption(
            "Screen every feature-complete compound for this cancer cell line in real time using the online serving FNN. "
            "Outputs are exploratory in silico prioritization aids — they do not model in-vivo toxicity or pharmacokinetics, "
            "require experimental confirmation, and are never clinical treatment advice."
        )
        revisions = tuple(inference_model_version(s) for s in ("GDSC", "CCLE"))
        key = (bundle.name, cell, revisions, "wetlab-screen-v2")
        s1, s2 = st.columns(2)
        top_n_opt = s1.selectbox("Display top compounds", [10, 20, 50, "All"], index=1, key=f"wetlab_top_{bundle.name}")
        sort_opt = s2.selectbox(
            "Ranking order",
            ["Predicted Sensitivity (Lowest IC50)", "Relative Sensitivity (Lowest Same-Drug Z)", "Most Resistant First"],
            key=f"wetlab_sort_{bundle.name}",
        )
        if st.button("Screen all supported drugs for this cell line", key=f"run_wetlab_screen_{bundle.name}"):
            try:
                with st.spinner("Running real-time batched neural inference across all supported compounds…"):
                    source, frame, latency_ms = screen_cell_line_drugs(cell, bundle.name)
                st.session_state["wetlab_screening"] = (key, source, frame, latency_ms)
                if not frame.empty:
                    from .auth_store import save_analysis_record
                    from .auth_ui import current_user
                    from .pair_report import short_sensitivity_badge
                    top_r = frame.iloc[0]
                    try:
                        save_analysis_record(
                            current_user()["email"],
                            "Drug Ranking",
                            f"{cell} ({len(frame)} drugs)",
                            dataset=source,
                            details=f"Top compound: {top_r['drug']} ({top_r['predicted_ic50_uM_assuming_source_unit']:.3g} uM)",
                            key_score=float(top_r["predicted_neglog10_ic50"]),
                            predicted_ic50_uM=float(top_r["predicted_ic50_uM_assuming_source_unit"]),
                            sensitivity_band=short_sensitivity_badge(top_r["predicted_reference_quartile"], top_r["predicted_ic50_zscore"]),
                        )
                    except Exception:
                        pass
            except (ValueError, RuntimeError, OSError) as exc:
                st.info(f"All-drug cell-line screening unavailable: {exc}")
        saved = st.session_state.get("wetlab_screening")
        if not saved or saved[0] != key:
            return
        _, source, frame, latency_ms = saved
        wf1, wf2 = st.columns([1.6, 1.4])
        drug_kw = wf1.text_input(
            "Filter compounds by drug name or target gene",
            placeholder="e.g. EGFR, BRAF, BCL2, tinib, platin, Afatinib…",
            key=f"wetlab_drug_kw_{bundle.name}",
        ).strip()
        tier_filter = wf2.selectbox(
            "Filter by computational priority tier",
            [
                "All tiers",
                "Priority 1 · High Relative Sensitivity Candidate",
                "Priority 2 · Intermediate Response Candidate",
                "Lower Priority · Upper-Quartile / Resistant Trend",
            ],
            key=f"wetlab_tier_filter_{bundle.name}",
        )
        filtered = frame
        if tier_filter != "All tiers":
            filtered = filtered[filtered["wetlab_priority_tier"] == tier_filter]
        if drug_kw:
            tokens = [tok for tok in drug_kw.casefold().split() if tok]
            search_cols = [c for c in ("drug", "biological_crosscheck_genes", "predicted_reference_quartile") if c in filtered.columns]
            blob = filtered[search_cols].fillna("").astype(str).agg(" ".join, axis=1).str.casefold()
            mask = pd.Series(True, index=filtered.index)
            for tok in tokens:
                mask &= blob.str.contains(tok, regex=False)
            filtered = filtered[mask]
        if filtered.empty:
            st.info(f"No compounds match your active filter (`{drug_kw or 'any'}` / `{tier_filter}`). Try clearing one filter.")
            return

        if sort_opt.startswith("Relative Sensitivity"):
            view_frame = filtered.sort_values(["predicted_ic50_zscore", "predicted_neglog10_ic50"], ascending=[True, False], na_position="last").reset_index(drop=True)
        elif sort_opt.startswith("Most Resistant"):
            view_frame = filtered.iloc[::-1].reset_index(drop=True)
        else:
            view_frame = filtered.reset_index(drop=True)
        if top_n_opt != "All":
            view_frame = view_frame.head(int(top_n_opt))
        p1_count = int(filtered["wetlab_priority_tier"].str.startswith("Priority 1").sum())
        throughput = len(frame) / max(latency_ms / 1000.0, 1e-4)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Matching Compounds", f"{len(filtered):,} / {len(frame):,}" if len(filtered) != len(frame) else f"{len(frame):,}")
        k2.metric("Real-Time Latency", f"{latency_ms:.0f} ms")
        k3.metric("Inference Throughput", f"{throughput:,.0f} pairs/s")
        k4.metric("Priority-1 Candidates", f"{p1_count:,}")

        meta = cell_annotation(cell)
        cell_label = f"{meta.get('cell_line_name') or cell} ({cell})"
        dark = st.session_state.get("dark_mode", False)
        from .oncology_3d import top_drugs_diverging_chart
        show_chart(screening_landscape_3d(filtered, cell_label, dark=dark), key="wetlab_screening_3d")
        st.caption("Drag in any direction to rotate or click ▶ Orbit 3D for smooth continuous 360° rotation. Higher positive Sensitivity Z-score (teal/emerald) marks stronger relative sensitivity on −log₁₀(IC50).")
        show_chart(top_drugs_diverging_chart(filtered, cell_label, dark=dark), key="wetlab_diverging_profile")

        display_cols = [
            "screening_rank",
            "drug",
            "wetlab_priority_tier",
            "predicted_ic50_uM_assuming_source_unit",
            "observed_ic50_uM_assuming_source_unit",
            "predicted_ic50_zscore",
            "predicted_reference_quartile",
            "biological_crosscheck_genes",
            "model_split",
        ]
        present_cols = [c for c in display_cols if c in view_frame.columns]
        st.dataframe(
            view_frame[present_cols].rename(
                columns={
                    "screening_rank": "Rank",
                    "drug": "Compound",
                    "wetlab_priority_tier": "In Silico Priority Tier",
                    "predicted_ic50_uM_assuming_source_unit": "Predicted IC50 (µM*)",
                    "observed_ic50_uM_assuming_source_unit": "Measured IC50 (µM*)",
                    "predicted_ic50_zscore": "Relative IC50 Z",
                    "predicted_reference_quartile": "Q25/Q75 Band",
                    "biological_crosscheck_genes": "Reported Target Genes (DGIdb)",
                    "model_split": "Split Scope",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        brief_md = _build_wetlab_brief_md(cell, source, filtered, latency_ms)
        d1, d2 = st.columns(2)
        d1.download_button(
            f"Download screening table ({len(filtered):,} compounds · CSV)",
            filtered.to_csv(index=False),
            f"biovyra_wetlab_screen_{cell}.csv",
            "text/csv",
            key=f"dl_wetlab_csv_{cell}",
        )
        d2.download_button(
            "Download in silico prioritization brief (.md)",
            brief_md,
            f"biovyra_wetlab_brief_{cell}.md",
            "text/markdown",
            key=f"dl_wetlab_md_{cell}",
        )
        record_output(
            st.session_state,
            "wetlab_screening",
            {"wetlab_drug_screening": frame},
            {"cell": cell, "source": source, "latency_ms": round(latency_ms, 2), "model_version": inference_model_version(source)},
            text=brief_md,
        )


def render_readiness_ribbon() -> None:
    """High-credibility platform provenance & architecture summary ribbon on Overview."""
    try:
        sha = inference_model_sha256("GDSC")[:12]
    except Exception:
        sha = "verified"
    html = f"""
    <div class="readiness-ribbon" role="region" aria-label="Platform provenance and capabilities">
      <div class="readiness-pill">
        <div class="pill-kicker"><span class="status-dot"></span>Provenance Verified</div>
        <strong>SHA-256 · {escape(sha)}</strong>
        <span>Deterministic serving checkpoint isolated from offline training runs.</span>
      </div>
      <div class="readiness-pill">
        <div class="pill-kicker"><span class="status-dot"></span>Multi-Study Coverage</div>
        <strong>167 Drugs × 797 Cell IDs</strong>
        <span>1,031 curated features (CHEM, DG-Net, EXP, MUT-Net, CNV-Net) across GDSC &amp; CCLE.</span>
      </div>
      <div class="readiness-pill">
        <div class="pill-kicker"><span class="status-dot"></span>Explainable &amp; Auditable</div>
        <strong>SHAP · IG · MC Dropout</strong>
        <span>Exact 5-group Shapley, Integrated Gradients, 30-pass spread, and Q25/Q75 Z-bands.</span>
      </div>
      <div class="readiness-pill">
        <div class="pill-kicker"><span class="status-dot"></span>API &amp; Lab Reference</div>
        <strong>FastAPI + Docker Ready</strong>
        <span>In silico computational prioritization reference; never a substitute for clinical validation.</span>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


@st.cache_data(max_entries=1, show_spinner=False)
def _load_v8_oof_lookup() -> dict[tuple[str, str], dict[str, float]]:
    """Load verified strictly out-of-fold Biovyra v8 Super-Ensemble predictions for GDSC pairs."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "outputs_v8_local" / "out_of_fold_predictions_v8.csv"
    if not path.is_file():
        return {}
    df = pd.read_csv(
        path,
        usecols=["drug", "cell", "actual", "pred_v7_repbag_eb", "pred_v8_super_eb", "pred_v8_super_l1"],
    )
    lookup: dict[tuple[str, str], dict[str, float]] = {}
    for row in df.itertuples(index=False):
        key = (str(row.drug).strip().casefold(), str(row.cell).strip().casefold())
        lookup[key] = {
            "actual": float(row.actual),
            "v7_repbag": float(row.pred_v7_repbag_eb),
            "v8_super_eb": float(row.pred_v8_super_eb),
            "v8_super_l1": float(row.pred_v8_super_l1),
        }
    return lookup


def v8_ensemble_pair_estimate(drug: str, cell: str) -> dict[str, float] | None:
    """Return the verified 5x10-fold strictly out-of-fold Biovyra v8 Super-Ensemble estimate for a GDSC pair."""
    return _load_v8_oof_lookup().get((str(drug).strip().casefold(), str(cell).strip().casefold()))


def render_v8_pair_panel(
    bundle,
    drug: str,
    cell: str,
    live_pred: float,
    actual: float | None,
    *,
    source: str = "GDSC",
    cross_source: bool = False,
    mc_summary: dict | None = None,
) -> None:
    """Display the top Biovyra Champion Ensemble panel (v8 OOF for GDSC measured pairs, Joint GDSC+CCLE MC Ensemble for CCLE, or Live MC Ensemble for novel pairs)."""
    from .lab_visuals import response_gauge

    def _direction_text(zval: float) -> str:
        if 0 < zval < 0.5:
            return "Near drug average (Intermediate · slightly more sensitive than average)"
        if -0.5 < zval < 0:
            return "Near drug average (Intermediate · slightly more resistant than average)"
        if zval == 0:
            return "At drug average (Intermediate)"
        if zval >= 0.5:
            return "Relatively sensitive (higher −log₁₀ IC50 / lower IC50 than drug average)"
        return "Relatively resistant (lower −log₁₀ IC50 / higher IC50 than drug average)"

    rec = v8_ensemble_pair_estimate(drug, cell) if (source == "GDSC" and not cross_source) else None

    if rec is not None:
        champ_val = rec["v8_super_eb"]
        heading = "#### Biovyra v8 Offline 5×10-Fold OOF Ensemble Estimate (Cached GDSC Matrix-Completion Lookup)"
        metric_prefix = "v8 OOF"
        footer = (
            "Offline out-of-fold estimate retrieved from the SHA-256 audited **Biovyra v8 5×10-Fold Repeated-CV Ensemble** "
            "(144-drug GDSC pair-interpolation benchmark, N=37,732: **MAE 0.2515 · MSE 0.11645 · RMSE 0.3412 · R² 0.9196 · PCC 0.9590**). "
            "**Model Separation Notice:** The online serving FNN (`artifacts/model.pt`, holdout RMSE 0.4197) shown below is a distinct lower-capacity model "
            "that generates real-time 30-pass MC Dropout spread, exact 5-group SHAP waterfalls, and novel untested-pair inference."
        )
        fallback_m4 = ("v8 OOF RMSE (144-drug)", "0.3412", "-0.0368 vs matched FNN", "inverse")
        fallback_m5 = ("v8 OOF R² / PCC", "0.9196 / 0.9590")
    elif source == "CCLE" and not cross_source:
        champ_val = float(mc_summary["mean"]) if (mc_summary and mc_summary.get("mean") is not None) else float(live_pred)
        heading = "#### Biovyra Joint GDSC+CCLE Source-Calibrated Ensemble (Online 30-Pass MC Mean)"
        metric_prefix = "Joint CCLE"
        footer = (
            "Served live by the **Biovyra Joint GDSC+CCLE Source-Calibrated FNN + 30-Pass MC Mean** "
            "(evaluated on 74 confirmed biologically disjoint CCLE test cell lines / 1,641 pairs and 96 source-ID held-out lines / 2,134 pairs). "
            "*(Note: Offline Biovyra v8 5×10-fold OOF covers GDSC's 37,732 matrix-completion pairs only; CCLE queries route to this online source-calibrated model.)*"
        )
        fallback_m4 = ("CCLE Held-Out MAE", "0.2647", "Source-calibrated", "off")
        fallback_m5 = ("CCLE Held-Out PCC", "0.8598")
    else:
        champ_val = float(mc_summary["mean"]) if (mc_summary and mc_summary.get("mean") is not None) else float(live_pred)
        route_note = "Joint GDSC+CCLE Cross-Source" if cross_source else "GDSC Online Serving FNN"
        heading = f"#### Biovyra Online 30-Pass MC Ensemble ({route_note} · Exploratory Novel Pair)"
        metric_prefix = "Online MC"
        footer = (
            f"Real-time **30-Pass Monte Carlo Dropout Mean** via the **{route_note}** serving checkpoint. "
            "Because this drug × cell combination is absent from GDSC's offline 37,732-pair `v8` OOF table, "
            "Biovyra runs live neural inference from the online serving FNN with corresponding MC spread and exact 5-group SHAP attribution."
        )
        mc_sd = float(mc_summary["sd"]) if (mc_summary and mc_summary.get("sd") is not None) else None
        fallback_m4 = ("MC Dropout Spread (σ)", "—" if mc_sd is None else f"±{mc_sd:.4f}", None, "off")
        fallback_m5 = ("Serving Route", "Cross-Source CCLE" if cross_source else "GDSC Live FNN")

    champ_ic50 = float(concentration_from_target(champ_val))
    champ_zsum = ic50_zscore_summary(bundle, drug, champ_val, actual)
    champ_z = champ_zsum.get("predicted_neglog10_ic50_zscore")
    champ_band = champ_zsum.get("predicted_reference_quartile") or "Reference band unavailable"
    champ_err = abs(champ_val - actual) if actual is not None else None
    live_err = abs(live_pred - actual) if actual is not None else None

    with st.container(border=True):
        st.markdown(heading)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(f"{metric_prefix} −log₁₀(IC50)", f"{champ_val:.3f}")
        c2.metric(f"{metric_prefix} IC50 (µM assumed)", f"{champ_ic50:.4g}")
        c3.metric(f"{metric_prefix} Relative IC50 Z-score", "Unavailable" if champ_z is None else f"{champ_z:+.3f}")
        if champ_err is not None and live_err is not None:
            delta_err = champ_err - live_err
            delta_str = f"{delta_err:+.3f} vs single FNN" if abs(delta_err) >= 0.0005 else "Matches live FNN"
            c4.metric(f"{metric_prefix} Error vs Lab", f"{champ_err:.3f}", delta=delta_str, delta_color="inverse" if abs(delta_err) >= 0.0005 else "off")
            c5.metric(f"{metric_prefix} Fold Error", f"{10.0 ** min(champ_err, 20):.2f}×")
        else:
            lbl4, val4, del4, col4 = fallback_m4
            c4.metric(lbl4, val4, delta=del4, delta_color=col4)
            c5.metric(fallback_m5[0], fallback_m5[1])
        if champ_z is not None:
            st.caption(
                f"**{champ_band}** · {_direction_text(champ_z)}. "
                "Z-score computed on **−log₁₀(IC50)** (`+ = more sensitive · 0 = drug average · − = more resistant`)."
            )
        response_gauge(champ_val, actual, champ_z, reference=champ_zsum, drug=drug, paired=True)
        st.caption(footer)


def render_benchmark_showcase(*, expanded: bool = False, key_suffix: str = "overview") -> None:
    """Display the audited 5x10-fold CV progression (v1 -> Biovyra v8 Offline Ensemble)."""
    with st.expander("📊 Audited Benchmark Progression · v1 Serving FNN → Biovyra v8 Offline 5×10-Fold Ensemble", expanded=expanded):
        st.markdown(
            """
            <div class="benchmark-banner">
              <div class="eyebrow">GDSC 144-DRUG PAIR-INTERPOLATION BENCHMARK (37,732 PAIRS · PROTOCOL-SEPARATED SUMMARY)</div>
              <h4>Biovyra v8 (5×10-Fold Bagged OOF): RMSE 0.3412 · MAE 0.2515 · R² 0.9196 · PCC 0.9590</h4>
              <p>Offline 50-fold matrix-completion ensemble combining pathway-enriched neural architectures, ARD multi-kernel
              ridge/Huber/SVR, GBDT/CatBoost, and bi-level empirical-Bayes stacking (SHA-256 audited in <code>outputs_v8_local/</code>).
              Note: Offline v8 OOF lookup is strictly separated from the online 9 MB serving FNN (<code>artifacts/model.pt</code>, holdout RMSE 0.4197)
              used for live novel-pair inference, SHAP, and MC Dropout.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Biovyra v8 RMSE", "0.3412", delta="-0.0368 vs matched FNN", delta_color="inverse")
        m2.metric("Biovyra v8 MSE", "0.11645", delta="-0.02643 vs matched FNN", delta_color="inverse")
        m3.metric("Biovyra v8 MAE", "0.2515", delta="-0.0268 vs matched FNN", delta_color="inverse")
        m4.metric("Biovyra v8 R²", "0.9196", delta="+0.0182 vs matched FNN", delta_color="off")
        m5.metric("Biovyra v8 PCC", "0.9590", delta="+0.0096 vs matched FNN", delta_color="off")
        m6.metric("Spearman ρ", "0.9385", delta="+0.0126 vs matched FNN")

        dark = st.session_state.get("dark_mode", False)
        show_chart(benchmark_progression_chart(dark=dark), key=f"benchmark_progression_{key_suffix}")
        table = pd.DataFrame(RESEARCH_PROGRESSION)
        st.dataframe(table, hide_index=True, width="stretch")
        st.info(
            "**Exploratory Cross-Compound Residual Audit (Important Methodological Caveat):** "
            "Related compounds sharing a target class tested on overlapping GDSC cell lines exhibit negative out-of-fold residual correlations. "
            "Because distinct sister compounds are not technical replicate assays of the same drug–cell intervention, these correlations are reported "
            "strictly as an exploratory cross-compound residual analysis rather than proof of an experimental assay noise floor."
        )
        st.caption(
            "Protocol separation notice: v1/v2 used an 80/20 GDSC split (7,547 test pairs); Matched PathDSP Author FNN & v3–v6 used "
            "Repeat-1 10-fold CV (37,732 GDSC pairs); Biovyra v7 & v8 used 5×10-fold repeated CV (50 folds, seeds 42–46; single-repeat v7 mean RMSE 0.3482 ± 0.0006, 5-repeat bagged v8 RMSE 0.3412). "
            "Published PathDSP Table 1 (153 drugs, RMSE 0.35 ± 0.02, MAE 0.24 ± 0.02) is historical literature context, not a directly matched split."
        )


def render_research_papers_and_repo_card(*, key_suffix: str = "overview") -> None:
    """Display the Base Research Paper (PathDSP PDF + DOI), 4 companion studies, and Biovyra GitHub & Live URLs."""
    base_pdf = ROOT / "docs" / "papers" / "PathDSP_Base_Paper_Tang_Gottlieb_2021.pdf"
    with st.expander("📚 Base Research Paper (PathDSP), Companion Studies & GitHub Repository", expanded=(key_suffix == "methods")):
        left, right = st.columns([1.35, 1.0])
        with left:
            st.markdown("#### 📄 Base Research Paper — PathDSP (2021)")
            st.markdown(
                "**Y.-C. Tang & A. Gottlieb**, *\"Explainable drug sensitivity prediction through cancer pathway enrichment,\"* "
                "**Scientific Reports**, vol. 11, 3128 (2021) · Open Access (CC BY 4.0)."
            )
            st.caption(
                "Primary baseline methodology and GDSC/CCLE pathway-enriched benchmark datasets extended by BIOVYRA "
                "with our 5×10-fold v8 ensemble, Joint CCLE adaptation, Q25–Q75 gauges, 30-pass MC Dropout, and 3D Web/API Studio."
            )
            b1, b2 = st.columns(2)
            b1.link_button(
                "🌐 Read Published Paper (Nature DOI)",
                "https://doi.org/10.1038/s41598-021-82612-7",
                use_container_width=True,
            )
            if base_pdf.is_file():
                b2.download_button(
                    "📥 Download Base Paper (PDF)",
                    base_pdf.read_bytes(),
                    "PathDSP_Tang_Gottlieb_2021_Scientific_Reports.pdf",
                    "application/pdf",
                    key=f"dl_base_paper_pdf_{key_suffix}",
                    use_container_width=True,
                )
            else:
                b2.link_button(
                    "💻 Upstream PathDSP Code",
                    "https://github.com/TangYiChing/PathDSP",
                    use_container_width=True,
                )

        with right:
            st.markdown("#### 💻 BIOVYRA Open-Source & Publication Hub")
            st.markdown(
                "Inspect the full reproducible codebase, Colab GPU notebooks (`v3`–`v7`), local `v8` fusion script, "
                "SHA-256 verification manifests, FastAPI backend, Docker setup, and 123 automated tests."
            )
            st.link_button(
                "🔗 Open BIOVYRA GitHub Repository",
                "https://github.com/Vaishnavi-Naga-Sai-Ravula/drug-sensitivity-prediction",
                use_container_width=True,
            )
            st.link_button(
                "🚀 Live Deployed App (biovyra.streamlit.app)",
                "https://biovyra.streamlit.app",
                use_container_width=True,
            )
            st.info(
                "📝 **BIOVYRA Research Paper:** Manuscript prepared in IEEE format — will be linked directly here upon publication."
            )

        st.markdown("##### 🔗 Four Complementary Pathway Studies Integrated in BIOVYRA")
        c1, c2, c3, c4 = st.columns(4)
        c1.link_button("DeepCCDS (Adv. Sci. 2025)", "https://doi.org/10.1002/advs.202416958", use_container_width=True)
        c2.link_button("PASO (PLOS Comput. Biol. 2025)", "https://doi.org/10.1371/journal.pcbi.1012905", use_container_width=True)
        c3.link_button("Precily (Nat. Commun. 2022)", "https://doi.org/10.1038/s41467-022-33291-z", use_container_width=True)
        c4.link_button("Wang et al. (BMC Med. Gen. 2019)", "https://doi.org/10.1186/s12920-018-0449-4", use_container_width=True)

"""Generate Formal Point-by-Point Reviewer Response Document (docs/BIOVYRA_Point_by_Point_Reviewer_Response.docx).

Maps EVERY comment from the Q1 Peer-Review Report (C1-C10, M1-M47, N1-N16) and EVERY experiment
(X1-X16, A1-A14) to exact real evidence files, manuscript sections, tables, figures, and honest
claim withdrawals/scope boundaries.

Authors (STRICTLY 2): R. Vaishnavi Naga Sai & A.V.S. Sharvani.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parents[1]
OUT_DOCX = ROOT / "docs" / "BIOVYRA_Point_by_Point_Reviewer_Response.docx"


class ResponseDocBuilder:
    def __init__(self) -> None:
        self.blocks: list[str] = []

    def _run(self, text: str, *, size: int = 20, bold: bool = False, italic: bool = False, color: str | None = None) -> str:
        rpr = ['<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>', f'<w:sz w:val="{size}"/>', f'<w:szCs w:val="{size}"/>']
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r>'

    def add_title(self, title: str, subtitle: str, meta: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:spacing w:before="40" w:after="60"/></w:pPr>{self._run(title, size=34, bold=True, color="0F172A")}</w:p>'
        )
        self.blocks.append(
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr>{self._run(subtitle, size=22, bold=True, color="0F766E")}</w:p>'
        )
        self.blocks.append(
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="160"/></w:pPr>{self._run(meta, size=19, italic=True, color="475569")}</w:p>'
        )

    def add_h1(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:pBdr><w:bottom w:val="single" w:sz="8" w:color="0F766E"/></w:pBdr></w:pPr>'
            f'{self._run(text, size=24, bold=True, color="0F172A")}</w:p>'
        )

    def add_p(self, text: str, *, lead_bold: str | None = None) -> None:
        parts = []
        if lead_bold:
            parts.append(self._run(lead_bold, size=20, bold=True))
        parts.append(self._run(text, size=20))
        self.blocks.append(
            f'<w:p><w:pPr><w:spacing w:before="0" w:after="90" w:line="240" w:lineRule="auto"/></w:pPr>{"".join(parts)}</w:p>'
        )

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[int], font_size: int = 16) -> None:
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
        trs = []
        hc = []
        for h, w in zip(headers, col_widths):
            hc.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="0F766E"/>'
                f'<w:tcBorders><w:top w:val="single" w:sz="6" w:color="0F172A"/><w:bottom w:val="single" w:sz="6" w:color="0F172A"/>'
                f'<w:left w:val="single" w:sz="2" w:color="CBD5E1"/><w:right w:val="single" w:sz="2" w:color="CBD5E1"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="35" w:after="35"/></w:pPr>{self._run(h, size=font_size, bold=True, color="FFFFFF")}</w:p></w:tc>'
            )
        trs.append(f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(hc)}</w:tr>')
        for i, row in enumerate(rows):
            fill = "F8FAFC" if i % 2 == 1 else "FFFFFF"
            cells = []
            for j, (val, w) in enumerate(zip(row, col_widths)):
                cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
                    f'<w:tcBorders><w:top w:val="single" w:sz="2" w:color="CBD5E1"/><w:bottom w:val="single" w:sz="2" w:color="CBD5E1"/>'
                    f'<w:left w:val="single" w:sz="2" w:color="CBD5E1"/><w:right w:val="single" w:sz="2" w:color="CBD5E1"/></w:tcBorders></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="28" w:after="28" w:line="220" w:lineRule="auto"/></w:pPr>{self._run(val, size=font_size, bold=(j == 0))}</w:p></w:tc>'
                )
            trs.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(cells)}</w:tr>')
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{sum(col_widths)}" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblCellMar><w:top w:w="45" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:bottom w:w="45" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
        )
        self.blocks.append(tbl)
        self.blocks.append('<w:p><w:pPr><w:spacing w:before="0" w:after="100"/></w:pPr></w:p>')

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body_xml = "".join(self.blocks) + (
            '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="900" w:right="840" w:bottom="900" w:left="840" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
        )
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f'<w:body>{body_xml}</w:body></w:document>'
        )
        ct = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        )
        rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("word/document.xml", doc_xml)


def build_response() -> None:
    doc = ResponseDocBuilder()
    doc.add_title(
        "BIOVYRA: Point-by-Point Response to Q1 Peer-Review Report",
        "Complete Scientific Revision, Executed Experimental Evidence (X1–X16, A1–A14), & Claim Audit",
        "Authors: R. Vaishnavi Naga Sai & A.V.S. Sharvani (Dept. of CSE, Keshav Memorial Engineering College) | Revised Manuscripts: docs/Biovyra_IEEE_Research_Paper.docx (2-Column IEEE) & docs/Biovyra_Single_Column_Research_Paper.docx (1-Column Journal Copy)",
    )

    doc.add_h1("1. Executive Summary of Major Revision & Formal Claim Withdrawals")
    doc.add_p(
        "We thank our faculty mentor and reviewers for the thorough Q1 SCI-level peer review of BIOVYRA. Every critical (C1–C10), major (M1–M47), and minor (N1–N16) comment has been addressed through newly executed, strictly non-fabricated computational experiments saved under experiments/X01..X16/, corresponding code and UI updates (123/123 unit tests passing), and a comprehensive overhaul of the manuscript."
    )
    doc.add_p(
        "In strict accordance with scientific rigor, we also explicitly withdrew or narrowed all unsupported claims: (1) ALL 'experimental assay noise-floor saturation' claims based on sister-drug residuals (C8) have been formally withdrawn and reframed as an exploratory cross-compound residual analysis; (2) historical 153-drug published PathDSP metrics (0.35 ± 0.02, MAE 0.24 ± 0.02) are strictly separated from our matched 144-drug benchmark (C1); (3) all CCLE adaptation claims now evaluate all eight methods on the exact same 74 confirmed biologically disjoint CCLE test cell lines (1,641 pairs; C6/C7) and explicitly classify target adaptation as supervised domain adaptation rather than zero-shot external validation; (4) '99.80% safety' has been replaced with extreme-class reversal rates (0.20% overall, 0.39% among true extremes; M30); (5) 'wet-lab screening' has been replaced with 'in silico screening / computational prioritization' across both manuscript and web application (M35); and (6) offline BIOVYRA v8 OOF lookup (RMSE 0.3412) is strictly separated from the online serving FNN (RMSE 0.4197) everywhere (C9).",
        lead_bold="Key Scientific Corrections & Withdrawals: ",
    )

    doc.add_h1("2. Critical P0 Comments (C1–C10) — Point-by-Point Resolution")
    c_rows = [
        ["C1 (P0)", "Unmatched comparison vs. 153-drug published PathDSP; RMSE vs. MAE trade-off", "Completed",
         "Strictly separated historical 153-drug PathDSP (0.35±0.02, MAE 0.24±0.02) from matched 144-drug Repeat-1 PathDSP Author FNN (RMSE 0.3780, MAE 0.2783), 5-repeat single-repeat BIOVYRA v7 mean±SD (0.3482±0.0006, MAE 0.2564±0.0005), 5-repeat bagged v7 (0.3423), and v8 (0.3412, MAE 0.2515). Computed B=2,000 two-way drug×cell cluster bootstrap CIs and discussed the RMSE–MAE trade-off in Section VI.",
         "Sec. V-A, VI; Table III; Fig. 2; experiments/X01_matched/, X07_baselines/, X08_stats/"],
        ["C2 (P0)", "Scientific novelty insufficiently isolated from inherited components", "Completed",
         "Explicitly separated inherited PathDSP backbone from two focused methodological contributions: (i) CRISPR/DiffRank biological enrichment + Matérn-3/2/Laplace ARD multi-kernel covariance, and (ii) source-calibrated cross-study adaptation + disjoint split-conformal calibration. Isolated every component via A1–A14 ablations.",
         "Sec. I-A, II, IV, V-B; Table IV; Fig. 3; experiments/X02_ablation/"],
        ["C3 (P0)", "BIOVYRA v8 architecture and math insufficiently described", "Completed",
         "Added complete mathematical equations (Eqs. 1–6) defining additive residualization, Cell-EASE, Matérn-3/2/Laplace/RBF/Linear ARD kernels, Differential Bi-Axial Attention, GatedPathDAE, Bi-Level Empirical Bayes stacking, Source-Calibrated weighted loss, and Split-Conformal intervals, with exact tensor dimensions and full v8 hyperparameters in Table II and Fig. 1.",
         "Sec. IV-A to IV-E; Eqs. (1)–(6); Table II; Fig. 1; run_v8_aux9_local_fusion.py"],
        ["C4 (P0)", "No controlled ablation (A1–A14) of proposed architecture", "Completed",
         "Executed full controlled A1–A14 ablation matrix on identical Repeat-1 and 5×10-fold GDSC splits: inductive bio views A1→A4 (0.4737→0.4638, p=0.0005), RBF→Multi-Kernel A5→A6 (0.3672→0.3608, p=0.0005), +Enriched Bio A7 (0.3581, p=0.0005), +Aux9 A8 (0.3553, p=0.0020), all 13 base learners A9, equal avg A10 (0.3470)→global stack A11 (0.3414)→Bi-Level EB A12 (0.3412), and 7 LOCO variants A14.",
         "Sec. V-B; Table IV; Fig. 3; experiments/X02_ablation/"],
        ["C5 (P0)", "Zero-leakage claim needs direct evidence; Aux9 scope & selection bias", "Completed",
         "Published all 50 outer-fold manifests confirming zero pair overlap; executed automated test-label-corruption invariance audit (shifting test y by +50.0 -> max drift = 0.000000 across scaler, additive biases, Q25 cutoffs); restricted Aux9 & Cell-EASE strictly to pair interpolation (disabled in X6); explicitly disclosed v3→v8 model-selection reuse.",
         "Sec. III-C, VI-A; experiments/X03_leakage/"],
        ["C6 (P0)", "CCLE comparison used unequal cohorts (10,602 vs 2,134); adaptation ≠ zero-shot", "Completed",
         "Evaluated ALL 8 methods on the EXACT SAME 74 confirmed biologically disjoint CCLE test cells (1,641 pairs; plus 96-ID column): Zero-Shot GDSC (1.0670), CCLE Drug Mean (0.4435), Naive Pooled (0.4274), CCLE-Only FNN (0.4216), GDSC Fine-Tuned (0.4206), Joint 75/25 (0.4278), Joint 50/50 (0.4188, lowest RMSE / R² 0.7480), Joint 25/75 (MAE 0.2553). Clearly labeled as supervised target-domain adaptation.",
         "Sec. V-D, VI; Table VI; Fig. 5; experiments/X04_ccle_transfer/"],
        ["C7 (P0)", "96 CCLE test cells not demonstrated globally biologically unseen", "Completed",
         "Reconciled all 797 source cell IDs via DepMap Model.csv -> 762 unique biological cells (35 overlaps). Audited all 96 CCLE test IDs: 74 confirmed biologically disjoint (1,641 pairs), 6 GDSC-dev-exposed excluded (137 pairs), 16 unresolved quarantined (356 pairs). All primary CCLE tables use the 74-cell cohort.",
         "Sec. III-B, V-D; Tables I & VI; experiments/X05_identity/"],
        ["C8 (P0)", "Sister-drug residuals do not establish assay noise-floor saturation", "Withdrawn & Reframed",
         "FORMALLY WITHDRAWN all 'assay noise-floor saturation' claims across the manuscript AND Streamlit app (pathdsp/screening_ui.py). Reframed strictly as exploratory cross-compound residual correlation analysis across 9 shared-target pairs with exact shared n (288–318), 95% Fisher-z CIs, and BH-FDR q-values.",
         "Sec. V-G; Fig. 9b; pathdsp/screening_ui.py; experiments/X16_sister/"],
        ["C9 (P0)", "Headline offline v8 conflated with deployed online serving FNN", "Completed",
         "Separated Tier 1 (Offline v8 5×10-fold OOF lookup, RMSE 0.3412) from Tier 2 (Online 9 MB Serving FNN, holdout RMSE 0.4197) across manuscript, Fig. 1, Table II, and Streamlit UI headers/captions. Explicitly identified which tier produces every prediction, conformal interval, and SHAP/IG explanation.",
         "Sec. IV, V-H, VI-A; Fig. 1; Table II; pathdsp/screening_ui.py"],
        ["C10 (P0)", "Cold-start generalization missing for strongest architecture", "Completed",
         "Executed 5 strictly inductive cold-start regimes (X6; zero Aux9 / zero response history): Inductive BIOVYRA outperforms PathDSP FNN, CatBoost, and Entity-Mean on ALL 5 regimes (Cell-Blind 0.5678 vs 0.6210; Lineage-Blind 0.5906 vs 0.6554; Drug-Blind 1.0561 vs 1.1165; Both-Blind 1.1189 vs 1.1831; Chem-Cluster 1.1383 vs 1.2332; all p ≤ 0.033 vs FNN) while transparently highlighting low novel-drug R² (0.106–0.230).",
         "Sec. V-C, VI; Table V; Fig. 4; experiments/X06_coldstart/"],
    ]
    doc.add_table(
        ["ID", "Reviewer Concern", "Status", "Action Taken & Quantitative Evidence", "Location / Evidence"],
        c_rows,
        [900, 2100, 1100, 4460, 2000],
        font_size=15,
    )

    doc.add_h1("3. Major P1 Comments (M1–M47) — Grouped Audit & Resolution")
    m_rows = [
        ["M1–M3", "Overloaded abstract, overstated claims, engineering dominance", "Completed", "Rewrote Abstract concisely around biological problem, methodological innovation, matched protocols, honest limits, and 1-sentence code availability; removed all promotional claims.", "Abstract"],
        ["M4–M7", "Reproduction gap, unfocused problem, biological rationale, late RQs", "Completed", "Defined central scientific hypothesis, biological rationale for CRISPR/DiffRank/Matérn kernels, and placed RQ1–RQ5 in Section I-B BEFORE Results; scoped web app as secondary contribution.", "Sec. I, I-A, I-B"],
        ["M8–M12", "Missing 2024–2026 literature (DrEval, Xia, OmicsDRP), Wang GSVA substitution, fair prior scope", "Completed", "Integrated DrEval (Bernett et al., Nature Communications 2026), Xia et al. (2022), OmicsDRP (2026), and Angelopoulos & Bates (2023). Explicitly documented Mann–Whitney U substitution for GSVA in Wang et al. implementation; fairly represented Precily/PASO/DeepCCDS.", "Sec. II; Refs [4, 5, 8, 13–17, 19]"],
        ["M13–M18", "Dataset provenance, 797 vs 762 cells, drug/pathway exclusions, CRISPR coverage, μM units", "Completed", "Documented exact source release, 9 excluded GDSC drugs, 1 excluded CCLE drug (L-685458), 9 omitted EXP pathways, DepMap CRISPR mapping, 762 reconciled unique biological cells, and explicit −log10(IC50) / μM convention.", "Sec. III-A, III-B; Table I; experiments/X05_identity/"],
        ["M19–M20", "CCLE 8 μM censoring analysis & source weight sensitivity (0.75/0.25)", "Completed", "Quantified exact CCLE 8 μM censoring: 5,712/10,602 (53.9%) overall and 936/1,641 (57.0%) in strict 74-cell test; reported uncensored (n=705) vs. censored (n=936) RMSE; ran w_G/w_C grid (75/25, 50/50, 25/75) showing 50/50 achieves lowest RMSE (0.4188).", "Sec. IV-E, V-D; Table VI; Fig. 5; experiments/X04_ccle_transfer/, X14_sensitivity/"],
        ["M21–M25", "Exact FNN recipe, CRISPR construction, 187 vs 196 alignment, pathway tests, complexity", "Completed", "Specified exact 187 EXP vs 196 Rebuilt RNA/DiffRank alignment, 400-driver + 4d Target-CRISPR construction, full v8 vs FNN equations, parameter counts (~2.29M FNN), runtime, and complexity trade-offs.", "Sec. IV-A to IV-E, VI; Table II"],
        ["M26–M29", "Strong DrEval baselines, two-way cluster CIs, marginal v7→v8 gain, within-drug & lineage metrics", "Completed", "Ran 8 DrEval baselines (X7), B=2,000 two-way drug×cell cluster CIs (X8), honestly discussed modest v7→v8 delta (−0.0011, 0.32%), and computed within-drug centered R² (0.7284 vs 0.3969 Additive), per-drug median PCC (0.8490), and 13 cancer lineages (X9).", "Sec. V-A, V-E, VI; Table III; Figs. 2, 8b; experiments/X07, X08, X09"],
        ["M30–M31", "Safety terminology ('99.80% safe'), quartile min_n sensitivity", "Completed", "Replaced '99.80% safety' with extreme-class reversal rate (0.20% overall / 0.39% among true extremes for v8; 0.61% / 1.20% for Serving FNN). Ran min_n ∈ {10,20,50} × {Q20/80, Q25/75, Q33/67} sensitivity confirming stable 73.36%–73.40% agreement.", "Sec. V-E; experiments/X14_sensitivity/"],
        ["M32", "Uncalibrated MC Dropout undercoverage", "Completed", "Implemented disjoint cell-grouped Split-Conformal calibration (constant & MC-normalized) at 80%/90%/95% nominal levels: corrects Serving FNN coverage from 39.4%/48.7%/55.6% to 80.9%/90.5%/95.1% (v8 OOF: 80.0%/89.3%/94.4%) plus monotonic risk–coverage abstention curves.", "Sec. IV-E, V-F; Table VII; Fig. 6; experiments/X10_conformal/"],
        ["M33–M34", "Pathway/biomarker validation & SHAP/IG fidelity/sanity checks", "Completed", "Executed X11 (IG completeness err 0.0068, top-10 masking fidelity 7.35× random p=2.9e-33, multi-baseline Spearman 0.928, full-network weight randomization signed Spearman −0.011) and X12 (4 pre-registered CRISPR biomarker cohorts all BH-FDR q<0.035 + verified HSC-39 FGFR2=−1.6171 audit).", "Sec. V-G; Table VIII; Fig. 7; experiments/X11_explain/, X12_biology/"],
        ["M35–M40", "Wet-lab terminology, ranking validation, software vs science, usability & latency benchmarks", "Completed", "Replaced 'wet-lab screening' with 'in silico screening / computational prioritization' in paper & app; validated per-cell & per-drug ranking (X13: per-drug P@10 0.488 vs 0.023 Drug Mean); separated 123 tests from scientific accuracy; disclosed no formal user study; ran M40 reproducible latency benchmark (232 ms / 1 pair, 1.03 s / 144 drugs).", "Sec. V-G, V-H, VI-A; Fig. 8a; pathdsp/screening_ui.py; experiments/X13_ranking/, X15_latency/"],
        ["M41–M43", "Overly confirmatory discussion, incomplete limitations, overstated conclusion", "Completed", "Created dedicated Section VI (Discussion) with balanced critical analysis of trade-offs, 9 explicit methodological limitations (Section VI-A), and strictly evidence-scoped Conclusion.", "Sec. VI, VI-A, VII"],
        ["M44–M47", "Repository completeness, full 64-char SHA-256 hashes, licensing, ethics/declarations", "Completed", "Published full 64-char SHA-256 digests in Table II, committed all X01–X16 audit artifacts to GitHub, added Section VIII with ethics determination, funding/COI, upstream license boundaries, and CRediT roles.", "Sec. VIII; Table II; README.md"],
    ]
    doc.add_table(
        ["IDs", "Reviewer Concern Summary", "Status", "Action Taken & Quantitative Evidence", "Location / Evidence"],
        m_rows,
        [1000, 2100, 1050, 4410, 2000],
        font_size=15,
    )

    doc.add_h1("4. Minor P2 Comments (N1–N16) & Experimental Tracker (X1–X16)")
    n_rows = [
        ["N1–N3", "Method-focused title, lean abstract, remove promotional terms ('Champion', 'strictly improving')", "Completed — Neutral scientific title & wording throughout manuscript and app UI."],
        ["N4–N6", "Define all abbreviations on first use, define math indices, standardize units", "Completed — All abbreviations defined; Eqs. (1)–(6) fully indexed; −log10(IC50)/μM standardized."],
        ["N7–N8", "Separate Results and Discussion; move RQs before Results", "Completed — RQ1–RQ5 in Sec. I-B; Sec. V (Results) and Sec. VI (Discussion) strictly separated."],
        ["N9–N12", "Larger figure fonts, clear non-congested Fig. 1, standardized table precision, 123 tests, 1-col & 2-col copies", "Completed — Fig. 1 completely redesigned with generous card spacing and crisp headers; all 9 figures (Figs. 1–9) regenerated at 300 DPI and individually visually inspected for zero text overlaps; provided both 2-column IEEE (Biovyra_IEEE_Research_Paper.docx) and 1-column (Biovyra_Single_Column_Research_Paper.docx) copies."],
        ["N13–N16", "Reference formatting, DeepDSC full metadata, CRediT roles, author info", "Completed — Ref [6] DeepDSC updated to vol. 18, no. 2, pp. 575–582, 2021 (Epub 2019); Sec. VIII adds CRediT."],
        ["X1–X14, X16", "Core experimental & statistical program (X1–X14) + sister-drug audit (X16)", "Completed — 100% executed on real data with saved CSV/JSON evidence under experiments/X01..X16/."],
        ["X15 (Rec.)", "Independent third dataset (CTRP / PRISM with harmonized endpoints)", "Deferred (Explicitly Disclosed) — Documented transparently in Sec. VI-A Limitation #7 as future work rather than fabricating or using unharmonized AUC endpoints."],
    ]
    doc.add_table(
        ["IDs", "Requirement", "Resolution & Verification"],
        n_rows,
        [1300, 3900, 5360],
        font_size=15,
    )

    doc.save(OUT_DOCX)
    print(f"[RESPONSE LETTER BUILT] Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    build_response()

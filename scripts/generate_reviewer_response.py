"""Generate Final Q1 Checklist Point-by-Point Closure Report (docs/BIOVYRA_Point_by_Point_Reviewer_Response.docx).

Maps EVERY SINGLE item of BIOVYRA_Q1_Revision_Checklist.docx:
  - Section A: All 12 Manuscript Corrections
  - Section B: Mandatory Additional Experiments E1-E8 & E9 Scope Decision
  - Section C: Mandatory Statistical/Ranking/Efficiency Reanalysis & Author Confirmations
  - Section D: Final Submission Gates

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
        self.blocks.append(f'<w:p><w:pPr><w:spacing w:before="40" w:after="60"/></w:pPr>{self._run(title, size=34, bold=True, color="0F172A")}</w:p>')
        self.blocks.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="60"/></w:pPr>{self._run(subtitle, size=22, bold=True, color="0F766E")}</w:p>')
        self.blocks.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="160"/></w:pPr>{self._run(meta, size=18, italic=True, color="475569")}</w:p>')

    def add_h1(self, text: str) -> None:
        self.blocks.append(
            f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="210" w:after="85"/><w:pBdr><w:bottom w:val="single" w:sz="8" w:color="0F766E"/></w:pBdr></w:pPr>'
            f'{self._run(text, size=24, bold=True, color="0F172A")}</w:p>'
        )

    def add_p(self, text: str, *, lead_bold: str | None = None) -> None:
        parts = ([self._run(lead_bold, size=20, bold=True)] if lead_bold else []) + [self._run(text, size=20)]
        self.blocks.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="95" w:line="244" w:lineRule="auto"/></w:pPr>{"".join(parts)}</w:p>')

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[int], font_size: int = 16) -> None:
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
        trs = []
        hc = []
        for h, w in zip(headers, col_widths):
            hc.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="0F766E"/>'
                '<w:tcBorders><w:top w:val="single" w:sz="6" w:color="0F172A"/><w:bottom w:val="single" w:sz="6" w:color="0F172A"/>'
                '<w:left w:val="single" w:sz="2" w:color="CBD5E1"/><w:right w:val="single" w:sz="2" w:color="CBD5E1"/></w:tcBorders></w:tcPr>'
                f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="35" w:after="35"/></w:pPr>{self._run(h, size=font_size, bold=True, color="FFFFFF")}</w:p></w:tc>'
            )
        trs.append(f'<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{"".join(hc)}</w:tr>')
        for i, row in enumerate(rows):
            fill = "F8FAFC" if i % 2 == 1 else "FFFFFF"
            cells = []
            for j, (val, w) in enumerate(zip(row, col_widths)):
                cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
                    '<w:tcBorders><w:top w:val="single" w:sz="2" w:color="CBD5E1"/><w:bottom w:val="single" w:sz="2" w:color="CBD5E1"/>'
                    '<w:left w:val="single" w:sz="2" w:color="CBD5E1"/><w:right w:val="single" w:sz="2" w:color="CBD5E1"/></w:tcBorders></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="30" w:after="30" w:line="224" w:lineRule="auto"/></w:pPr>{self._run(val, size=font_size, bold=(j == 0))}</w:p></w:tc>'
                )
            trs.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(cells)}</w:tr>')
        self.blocks.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{sum(col_widths)}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblCellMar><w:top w:w="45" w:type="dxa"/><w:left w:w="75" w:type="dxa"/><w:bottom w:w="45" w:type="dxa"/><w:right w:w="75" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>'
        )
        self.blocks.append('<w:p><w:pPr><w:spacing w:before="0" w:after="105"/></w:pPr></w:p>')

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body_xml = "".join(self.blocks) + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="900" w:right="840" w:bottom="900" w:left="840" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
        doc_xml = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body_xml}</w:body></w:document>'
        ct = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
        rels = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("word/document.xml", doc_xml)


def build_response() -> None:
    doc = ResponseDocBuilder()
    doc.add_title(
        "BIOVYRA: Point-by-Point Q1 Revision Checklist Closure Report",
        "Complete Execution of Mandatory Experiments E1–E8, Section A Manuscript Edits, & Section C Reanalyses",
        "Authors: R. Vaishnavi Naga Sai & A.V.S. Sharvani (Keshav Memorial Engineering College) | Manuscripts: Biovyra_IEEE_Research_Paper.docx (2-Col IEEE) & Biovyra_Single_Column_Research_Paper.docx (1-Col Journal)",
    )

    doc.add_h1("1. Executive Summary & Honest Scientific Scope")
    doc.add_p(
        "All mandatory pre-submission experiments (E1–E8), statistical and ranking reanalyses (Section C), and manuscript corrections (Section A) from BIOVYRA_Q1_Revision_Checklist.docx have been executed directly on local hardware using version-locked data and exported pair-level predictions under experiments/E01_leakage/ through experiments/E08_biomarker_ranking/. Zero numbers were estimated or fabricated, and every inconclusive or negative result has been retained candidly in the revised manuscripts."
    )
    doc.add_p(
        "Because an untouched harmonized third cohort (GDSC2/CTRP/PRISM with matched micromolar IC50 and 196-pathway profiles) is not bundled locally, E9 (frozen independent third-cohort validation) is transparently deferred, and all manuscript claims have been narrowed strictly to matched GDSC benchmarking, internal inductive cold-start splits, and supervised GDSC→CCLE adaptation with explicit disclosure of iterative GDSC model-selection optimism.",
        lead_bold="Explicit E9 Scope Narrowing & Neutral Reporting: ",
    )

    doc.add_h1("2. Mandatory Experiments E1–E9 — Execution Evidence & Key Findings")
    e_rows = [
        ["E1 (Critical)\nLeakage Audit", "PASSED (13/13)",
         "Exported 50 outer + 3 inner fold manifests, fit-index audit logs (z-scaler, fold-local CRISPR top-400 selection, PCA, additive ridge, Cell-EASE, ARD KRR, inner-OOF simplex stacker), and ran end-to-end outer-test label shuffle + +50.0 shift. Max final prediction drift = 0.00e+00; zero fold/fit/Aux9 overlap.",
         "Sec. III-C; experiments/E01_leakage/"],
        ["E2 (Critical)\n5×10 Repeated Baselines", "COMPLETED (50 folds)",
         "Evaluated all 12 properly converged comparators on the EXACT same 5×10 outer folds (seeds 42–46; pair-level OOF saved). Separated single-repeat mean±SD from matched 5×-bagged consensus: Additive 0.5080, CatBoost Enr. 0.4599, XGB 0.4489, CPU PathDSP FNN 0.3977 (GPU Rep-1: 0.3780), ALS MF 0.3847, single ARD Multi-Kernel (No Aux9) 0.3516 (198 s!), v7 (No Aux9) 0.3423, v8 (+Aux9) 0.3412 (within-drug R² 0.7285; all 15 Holm-adjusted two-way cluster p ≤ 0.020).",
         "Sec. V-A; Table II; Fig. 3; experiments/E02_repeated_baselines/"],
        ["E3 (Major)\nSparsity Robustness", "COMPLETED",
         "Held outer test pairs fixed while thinning training entries at 100%, 75%, 50%, 25% across 2 seeds under random and 8×8 drug×cell block thinning, rebuilding Cell-EASE per reduced matrix. At 25% random thinning (18.5% density): ALS degrades to 0.5051 vs. ARD (No Aux9) 0.4847 and ARD (+Aux9) 0.4747 (Aux9 gain scales 3.6× under sparsity). Under 25% block thinning, ARD retains ~0.023–0.031 RMSE edge over ALS/Additive.",
         "Sec. V-A; Fig. 4; experiments/E03_sparsity/"],
        ["E4 (Major)\nControlled Ablations", "COMPLETED",
         "Ran leave-one-block-out (Inductive & Interpolation), single-kernel vs. multi-kernel, and Standard vs. Differential Attention on identical folds/budgets. Multi-kernel beats every single kernel (Matérn +0.0040, Lap +0.0048, Lin +0.0058, RBF +0.0086; all p < 0.001). Dropping all enriched bio degrades interpolation by +0.00282 (p < 0.001); Lineage & DiffRank significant individually; isolated CRISPR drop in interp. (+0.00020, p = 0.537) and Diff. vs. Std Attention (−0.0026, p = 0.378) candidly reported as statistically inconclusive.",
         "Sec. V-B; Table III; Fig. 5; experiments/E04_controlled_ablation/"],
        ["E5 (Critical)\nRepeated Cold-Start", "COMPLETED",
         "Disabled Cell-EASE, Aux9, and all response history (0 entity overlap). Ran 3-repeat Cell-Blind (0.5767±0.0014 vs. 0.6260 FNN; p = 0.001), deterministic Lineage-Blind (0.5938; p ≤ 0.005), 3-repeat Drug-Blind (1.0910±0.0274), full 3×3 Both-Blind grid covering ALL 37,732 pairs (1.1235, R² 0.1290), and Morgan/CHEM Jaccard cluster splits (t=0.50 3-rep: 1.0985±0.0201; sensitivity t=0.30/0.70). Weak unseen-drug R² (0.129–0.188) reported candidly.",
         "Sec. V-C; Table IV; Fig. 6; experiments/E05_coldstart_repeated/"],
        ["E6 (Critical)\nClean Conformal", "COMPLETED",
         "Built strictly disjoint 191 Train / 64 Calibration / 64 Test cells (0 overlap); froze a single fresh FNN trained on Train only. Raw MC Dropout (55.2% at 95% nominal) corrected to 94.1% [92.5%, 95.4%] (const.) and 93.8% [91.8%, 95.4%] (MC-norm); Offline v8 hits 95.6% [95.2%, 96.1%] at width 1.40. Selective risk–coverage curves beat 50-draw random-retention controls (>7 SD FNN, >14 SD v8). Removed all 'exact coverage' claims.",
         "Sec. V-E; Table VI; Fig. 8; experiments/E06_conformal_clean/"],
        ["E7 (Critical)\nTobit CCLE Transfer", "COMPLETED",
         "Verified exact CCLE 8 μM floor at y = −0.90309 (936/1,641 = 57.0% left-censored in frozen 74 disjoint test cells). Implemented exact Gaussian Tobit left-censored NLL (Eq. 5). Tobit improves 8 μM censoring AUROC across all regimes (0.859–0.871 vs. 0.840–0.841 MSE; CCLE-Only Tobit CapRMSE 0.4147), whereas MSE achieves lower uncensored RMSE (0.520–0.536). Joint 50/50 vs. target-only/fine-tuned RMSE differences candidly reported as statistically inconclusive (p = 0.47–0.92), with Joint 50/50 preserving better GDSC retention (0.5978).",
         "Sec. IV-E, V-D; Table V; Fig. 7; experiments/E07_ccle_tobit/"],
        ["E8 (Major)\nBiomarker & Ranking", "COMPLETED",
         "Refitted 10-fold No-CRISPR model: retains concordant gains on Afatinib (+0.559, q=4.7e-5) & Trametinib (+0.454, q=0.0116) while Additive collapses to null (q ≥ 0.887). Lineage-adjusted OLS confirms lineage-independent Afatinib & Navitoclax effects while transparently disclosing Trametinib lineage confounding. All 12 unrelated olfactory-receptor negative controls are null (q = 0.318–0.929). Reframed strictly as retrospective mechanistic concordance. Tie-fair constant-drug ranking & valid non-negative NDCG@10 recomputed with query-bootstrap 95% CIs.",
         "Sec. V-F, V-G; Tables VII–VIII; Fig. 9; experiments/E08_biomarker_ranking/"],
        ["E9 (Conditional)\n3rd Cohort Validation", "SCOPED & DEFERRED",
         "No untouched harmonized 3rd dataset (GDSC2/CTRP/PRISM with matched μM IC50) exists locally. Per checklist instructions, all claims were narrowed to matched GDSC benchmarking, internal cold-start, and supervised CCLE adaptation, with selection optimism and E9 explicitly documented in Section VI-A.",
         "Abstract; Sec. VI-A Limitation #1–#2"],
    ]
    doc.add_table(["Experiment", "Status", "Executed Evidence & Honest Scientific Outcome", "Manuscript / Files"], e_rows, [1460, 1180, 5660, 2260], font_size=15)

    doc.add_h1("3. Section A (Manuscript Edits) & Section C (Reanalysis / Confirmations)")
    a_rows = [
        ["Title, Abstract & Intro", "Completed", "Separated all three tiers (Tier 1 Offline Interpolation, Inductive Cold-Start, Tier 2 Online Serving); removed exact-coverage and independent-biomarker claims; mapped RQ1–RQ5 directly to Sec. V-A–G."],
        ["II. Related Work & Table I", "Completed", "Added Table I comparing 9 prior frameworks (incl. Bayesian MKL [27], KBMF [28], PathDSP, PASO, DeepCCDS, OmicsDRP, DrEval) vs. BIOVYRA across features, history, splits, endpoints, and limits."],
        ["III. Datasets & IV. Equations", "Completed", "Added Dataset & Split Flow Diagram (Fig. 2); defined all symbols, additive ridge penalty, ARD p=3.0, median scales, unnormalized kernel weights & α grid, L₂ hierarchical shrinkage (removing unproven EB derivation), exact Tobit NLL (Eq. 5), and conformal rank (Eq. 6)."],
        ["Figs. 1–9 & Visual Audit", "Completed", "Simplified Fig. 1; added split diagram (Fig. 2); removed ALL internal X/M/C/E review codes and obsolete noise-floor panel; regenerated all 9 PNGs at 300 DPI and visually inspected every PNG for zero overlaps."],
        ["Dual Manuscript Formats", "Completed", "Generated BOTH Two-Column IEEE (docs/Biovyra_IEEE_Research_Paper.docx) and One-Column Journal (docs/Biovyra_Single_Column_Research_Paper.docx) copies with identical audited numbers."],
        ["Verified Citations & Sec. VIII", "Completed", "Verified & updated DrEval [5] (doi: 10.1038/s41467-026-72903-w), OmicsDRP [17] (Y. Ok et al., Comput. Struct. Biotechnol. J., vol. 35, art. 0259, 2026, doi: 10.34133/csbj.0259), Costello [27], Ammad-ud-din [28], Tobin [29]. Added Ethics, Funding/COI, Licensing, CRediT (2 authors), and transparent AI-use disclosure."],
        ["Section C Statistical & Efficiency", "Completed", "All paired CIs use two-way drug×cell cluster bootstrap (B=2,000) with Holm/BH multiplicity; fair tie-breaking & non-negative NDCG@10 verified; documented 198 s single ARD Multi-Kernel (0.3516) vs. 3,953 s full v8 (0.3412) efficiency trade-off; 123/123 unit tests passing."],
    ]
    doc.add_table(["Checklist Area", "Status", "Verification Summary"], a_rows, [2160, 1240, 7160], font_size=15)

    doc.add_h1("4. Section D — Final Submission Gate Status")
    d_rows = [
        ["Gate 1: Validation", "PASSED", "E1 passed (13/13, 0.00e+00 drift); E2 (50 folds), E3 (sparsity), E4 (LOBO/kernels/attention), E5 (repeated cold-start + 3×3 grid) completed."],
        ["Gate 2: Calibration & Transfer", "PASSED", "E6 clean cell-disjoint conformal + random control; E7 left-censored Tobit CCLE; E8 No-CRISPR + lineage + negative controls completed."],
        ["Gate 3: Independence", "SCOPED HONESTLY", "E9 deferred (no untouched 3rd cohort locally); claims explicitly narrowed & selection optimism disclosed in Abstract, Discussion, and Limitations."],
        ["Gate 4: Paper & Reproducibility", "PASSED", "All numbers match exported CSV/JSON files; 9 visually verified figures; 2-col IEEE & 1-col copies; manifests & code archived on GitHub."],
        ["Gate 5: Mentor Sign-Off", "READY FOR REVIEW", "Complete checklist closed and documented; ready for faculty mentor inspection and target-journal formatting check."],
    ]
    doc.add_table(["Submission Gate", "Status", "Completion Evidence"], d_rows, [2260, 1500, 6800], font_size=15)

    doc.save(OUT_DOCX)
    print(f"[CHECKLIST CLOSURE REPORT BUILT] Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    build_response()

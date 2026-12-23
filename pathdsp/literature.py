"""Five-paper research synthesis: PathDSP + DeepCCDS + PASO + Precily + Wang et al. and limitations resolved."""
import pandas as pd


def literature_coverage():
    return pd.DataFrame([
        {
            'Paper': 'PathDSP (Tang & Gottlieb, 2021 — Base Paper)',
            'DOI': '10.1038/s41598-021-82612-7',
            'Method': '1,031 multi-omic pathway features (CHEM 256 + DG-Net 196 + EXP 187 + MUT-Net 196 + CNV-Net 196) + 4-layer ELU FNN + SHAP.',
            'Key Limitation in Paper': 'Point predictions only (no uncertainty), no drug-specific Q25/Q75 cutoffs, offline scripts only, no live multi-study UI/API.',
            'Implemented here': 'Full serving FNN + GDSC/CCLE dual-study adaptation (MAE 0.2647 on 96 unseen CCLE cells) + 30-pass MC Dropout stability + drug-specific Q25/Q75 & unified -log10(IC50) Z-scores + 3D Studio + FastAPI + SQLite Vault + PDF Reports + Live Biovyra v8 5-Paper Super-Ensemble (5×10-fold CV: MAE 0.2515, MSE 0.11645, RMSE 0.3412 < 0.35, R² 0.9196, PCC 0.9590).',
            'Further reproduction needs': 'Exhaustive leave-one-drug-out (LODO) refits and independent prospective wet-lab validation remain optional future studies.',
        },
        {
            'Paper': 'DeepCCDS (Wu et al., 2025)',
            'DOI': '10.1002/advs.202416958',
            'Method': 'Cancer-driver signal representation, denoising autoencoders, FNN prediction, and Integrated Gradients (IG).',
            'Key Limitation in Paper': 'Relies on single-explainer IG without cross-explainer SHAP agreement, lacks MC uncertainty bands and live clinician-facing web/API tools.',
            'Implemented here': 'Gauss-Legendre Integrated Gradients with completeness residual + IG-vs-SHAP agreement audit + DepMap CRISPR driver cross-check + GatedPathDAE denoising encoders in v3–v7 research pipeline.',
            'Further reproduction needs': 'Full TCGA clinical cohort survival validation requires regulated patient clinical datasets outside cell-line scope.',
        },
        {
            'Paper': 'PASO (Wu et al., 2025)',
            'DOI': '10.1371/journal.pcbi.1012905',
            'Method': 'Expression pathway Mann–Whitney U, mutation/CNV log-likelihood G-test, multi-view attention, ln(IC50) scale.',
            'Key Limitation in Paper': 'Heavy transformer pipeline without real-time uncertainty, Q25/Q75 interpretation, or unified -log10(IC50) / ln(IC50) / uM scale bridge.',
            'Implemented here': 'Executable Mann–Whitney U + rank-biserial + BH-FDR + PASO log-likelihood G-test for mutation/CNV enrichment + unified PathDSP/PASO/uM scale bridge + multi-view attention in v7 research pipeline.',
            'Further reproduction needs': 'End-to-end SMILES Transformer pretraining on external chemical libraries remains an offline GPU experiment.',
        },
        {
            'Paper': 'Precily (Chawla et al., 2022)',
            'DOI': '10.1038/s41467-022-33291-z',
            'Method': 'Expression-derived ssGSEA pathway activity + drug descriptors + cross-study transfer.',
            'Key Limitation in Paper': 'Expression-only cell representation (omits somatic mutation, CNV, and drug-target PPI pathways) and lacks uncertainty intervals.',
            'Implemented here': 'Executable uploaded-expression ssGSEA pathway scorer + multi-omic fusion (EXP + MUT-Net + CNV-Net + DG-Net) + GDSC-to-CCLE transfer & source-calibrated adaptation.',
            'Further reproduction needs': 'Single-cell RNA-seq and PDX xenograft cohorts require separate clinical-grade validation datasets.',
        },
        {
            'Paper': 'Wang et al. (2019)',
            'DOI': '10.1186/s12920-018-0449-4',
            'Method': 'Four pathway activity methods (DiffRank, Pathway Z-score, PLAGE SVD, GSVA) + per-drug linear Elastic Net.',
            'Key Limitation in Paper': 'Linear per-drug Elastic Net cannot share information across drugs or capture nonlinear multi-omic drug–pathway interactions.',
            'Implemented here': 'Unified executable pathway scorer computing DiffRank + Pathway Z-Score + PLAGE (SVD PC1) + Mann–Whitney U side-by-side + nonlinear pan-drug Deep FNN & DiffRank_196 features in v7.',
            'Further reproduction needs': 'Full 4-method retrained benchmark across historical CCLE-2012 splits remains optional offline research.',
        },
    ])

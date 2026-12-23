"""Plain-language scientific definitions shared by the app and reports."""
import pandas as pd

TERMS=[
('Drug-specific quartile groups','Q25/Q75 of same-drug fitting log10(IC50) measurements. Lower/middle/upper reference groups describe relative panel position, not validated biological or clinical sensitive/intermediate/resistant classes. Ties may prevent exact 25/50/25 proportions.'),
('MC-dropout diagnostic','Repeated stochastic dropout passes summarize variability of a model approximation. Its mean is shown separately from the deterministic prediction. Small spread is not proof of accuracy; central draw percentiles are not calibrated 95% prediction coverage or a clinical trust score.'),
('Biological evidence versus model estimate','A model estimate is computed from features. A matched assay response is a supplied experimental measurement; target annotations and CRISPR screening scores are supporting biological context. None alone proves patient benefit or a causal drug-response mechanism.'),
('CRISPR gene effect','Processed experimental score for the effect of knocking out a gene in a cell model. Lower scores generally indicate stronger growth depletion under the screen; this is not a drug IC50 or a drug-sensitive/resistant category.'),
('Gene dependency probability','A processed probability describing gene dependency under a CRISPR screening model. It is not the probability that a drug works or that a patient responds.'),
('IC50','Concentration associated with 50% inhibition of the measured assay endpoint under its experimental conditions. It is not a patient dose or a percentage probability that treatment works.'),
('µM / micromolar','Concentration unit: one millionth of a mole per litre. Conversions in this project remain conditional on the source-unit assumption.'),
('Observed / measured response','An experimental response in the supplied dataset for the exact drug–cell pair. Missing measurements are not filled with predictions.'),
('Predicted / model estimate','An estimate calculated from drug and cell-line features by the trained model; it can differ from measurement.'),
('−log10(IC50)','The model response scale. If IC50 uses µM, concentration is 10^(−target). A target of zero corresponds to 1 µM.'),
('Relative IC50 Z-score','(log10(IC50) − same-drug reference mean) / reference SD. Negative is below the mean, positive above, and zero at the mean. It is unbounded and is not a clinical cutoff.'),
('Relatively sensitive / resistant','Here these mean lower / higher log IC50 relative to the labeled same-drug reference. They do not establish absolute drug efficacy, patient sensitivity or clinical resistance.'),
('Mean / standard deviation (SD)','The reference average and spread. Display Z-scores use population SD (ddof=0), with at least two finite measurements and positive spread.'),
('Lineage, disease type and subtype','Recorded tissue/origin and disease annotations for a cell-line model. These are not inferred from the chosen drug and are not a patient diagnosis.'),
('GDSC / CCLE','Cancer cell-line research datasets with different screening contexts. Joint-model CCLE evaluation is distinct from independent GDSC-only external transfer.'),
('SMILES','A text representation of a molecular structure, used upstream to generate numerical chemistry features.'),
('Morgan fingerprint','Numerical encoding of local chemical structure patterns. This project loads supplied 256-bit drug fingerprints.'),
('Gene expression','Measurements of gene activity used upstream to derive cell-line pathway features.'),
('ssGSEA','Single-sample gene set enrichment analysis: summarizes a sample’s ranked gene-expression profile for each gene set/pathway.'),
('NetPEA','Network-based pathway enrichment analysis: uses gene-network proximity and randomized backgrounds to derive pathway enrichment features.'),
('RWR / Random Walk with Restart','A network diffusion procedure that spreads signal through connected genes while repeatedly returning to the seed genes.'),
('DG-Net','Drug-associated gene-network pathway enrichment features. They do not establish a clinical drug indication.'),
('Mutation / CNV','A DNA sequence change / copy-number variation. Their supplied network-derived pathway features describe cell lines.'),
('FNN','Fully connected neural network: the model mapping the numerical drug and cell-line features to a response estimate.'),
('SHAP','Feature attribution method explaining how model inputs contribute relative to a baseline. An attribution does not establish biological causation.'),
('MAE / RMSE','Mean absolute error / root mean squared error between prediction and measurement. Here reported on the supplied log response scale; RMSE emphasizes larger errors.'),
('R²','Performance relative to a constant mean-target baseline over an evaluation set. It can be negative; it is not a percentage of clinical success.'),
('Fold error','10^abs(predicted_target − observed_target), a symmetric concentration discrepancy. A value of 2 means a twofold difference.'),
('ROC / AUC / confusion matrix','Classification diagnostics using a specified threshold. This project’s exploratory threshold is not a validated clinical sensitivity cutoff.'),
('Training / validation / held-out test','Data used to fit weights / select models / estimate generalization. Linked biological identities must be considered across datasets.'),
('Calibration / conformal interval','Separate calibration data can construct uncertainty intervals. Nominal coverage depends on assumptions and must be tested; serving-checkpoint intervals are currently unavailable.'),
('Out-of-distribution (OOD)','An input different from the conditions represented during model development; prediction reliability may degrade.'),
('Matched-cell drug comparison','Comparison for one cell line. Lower predicted IC50 and negative relative Z-scores do not prove clinical superiority; drug-specific Z-score reference panels differ.'),
]

def glossary_table():
    return pd.DataFrame(TERMS,columns=['Term','Meaning in this project'])

def show_glossary():
    import streamlit as st
    with st.expander('📖 Model & glossary · understand the main terms'):
        st.dataframe(glossary_table(),hide_index=True,width='stretch')
        st.download_button('Download glossary CSV',glossary_table().to_csv(index=False),'pathdsp_glossary.csv','text/csv')

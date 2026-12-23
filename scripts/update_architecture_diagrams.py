"""Regenerate root-folder architecture diagrams; --check detects stale source snapshots."""
from pathlib import Path
import json,hashlib,subprocess,shutil,sys
ROOT=Path(__file__).resolve().parents[1]
WATCH=['scripts/update_architecture_diagrams.py','app.py','api.py','pathdsp/data.py','pathdsp/model.py','pathdsp/inference.py','pathdsp/ic50.py','pathdsp/uncertainty.py','pathdsp/biology.py','pathdsp/project_scope.py','pathdsp/interactive.py','pathdsp/error_landscape.py','pathdsp/evaluation_ui.py','artifacts/manifest.json','artifacts/ccle_adapted/manifest.json']
WATCH.extend(['pathdsp/project_brief.py','pathdsp/research_workflows.py','pathdsp/gene_set_workflow.py'])
WATCH.extend(['pathdsp/intro.py','pathdsp/milestone.py','pathdsp/pdf_report.py'])
WATCH.extend(['pathdsp/paper_extensions.py','pathdsp/literature.py'])
def hashes():return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in WATCH}
BASE=r'''digraph G {
 graph [rankdir=LR, bgcolor="#f7fafc", label="Original PathDSP paper workflow (2021) - method described in paper", labelloc=t, fontsize=23, pad=.35, nodesep=.4, ranksep=.6];
 node [shape=box,style="rounded,filled",fillcolor="#e3f2f2",color="#357985",fontname="Arial",fontsize=13]; edge [color="#547582",fontname="Arial",fontsize=11];
 drug [label="Drug inputs\nSMILES; target / off-target genes"];
 cell [label="Cancer cell inputs\nExpression; mutation; GISTIC CNV"];
 chem [label="PubChem + RDKit\n256-bit Morgan fingerprints"];
 dg [label="DGIdb + STRING network\nNetPEA / RWR\n196 drug pathway scores"];
 exp [label="ssGSEA / pathway sets\n196 expression pathways (paper)"];
 mut [label="Modified NetPEA / RWR\n196 mutation + 196 CNV pathways"];
 join [label="Concatenate five feature groups\nPaper-described total: 1,040\nFeature z-score normalization",fillcolor="#c8e9e5"];
 fnn [label="PathDSP FNN\n1000 / 800 / 500 / 100\nELU + dropout 0.1"];
 result [label="Predicted negative-log IC50\nRegression: MAE / RMSE"];
 shap [label="SHAP\nGlobal and local feature/pathway attribution"];
 val [label="Evaluation described in paper\n10-fold CV repeated 5 times\nLODO; LOCO\nGDSC-only external CCLE test",fillcolor="#fff0d4"];
 note [label="GDSC headline: 153 drugs / 319 cells\n144 drugs with DG-Net after exclusions\nCCLE headline: 24 drugs / 478 cells\nNo patient-treatment validation",fillcolor="#fff0d4"];
 drug -> chem; drug -> dg; cell -> exp;cell -> mut;
 chem -> join;dg -> join;exp -> join;mut -> join;join -> fnn;fnn -> result;fnn -> shap;fnn -> val;val -> note;
}'''
CURRENT=r'''digraph G {
 graph [rankdir=LR,bgcolor="#f7fafc",label="Current PathDSP Lab - implemented research system / separately marked experiments",labelloc=t,fontsize=22,pad=.35,nodesep=.4,ranksep=.6];
 node [shape=box,style="rounded,filled",fillcolor="#e3f2f2",color="#357985",fontname="Arial",fontsize=12];edge [color="#547582",fontname="Arial",fontsize=10];
 user [label="BIOVYRA intro / Streamlit research UI\nDrug + cell selection and session history\nPrepared feature upload / optional FastAPI"];
 data [label="Versioned prepared GDSC / CCLE bundle\nGDSC: 144 feature-ready drugs / 319 cell IDs\nCCLE: 23 feature-ready drugs / 478 cell IDs\n196 unique pathway labels; EXP has 187\n256 + 196 + 187 + 196 + 196 = 1,031 inputs"];
 route [label="Feature validation + source routing\nSaved fitting-only preprocessing\nMissing observation does not block inference"];
 gdsc [label="GDSC FNN checkpoint\nFixed pair fit / validation / holdout\nHistorical holdout reused"];
 ccle [label="Joint GDSC+CCLE FNN checkpoint\nSource-specific transforms / target inversion\nOriginal cell split has cross-source identity exposure"];
 pred [label="Deterministic negative-log10 IC50\nIC50 = 10^(-target), source microM assumed\nExisting prediction remains unchanged",fillcolor="#c8e9e5"];
 obs [label="Independent exact-pair assay lookup\nMeasured value or explicitly unavailable"];
 refs [label="Same-drug fitting reference\nRelative Z + additive Q25/Q75 bands\nGDSC first; labeled CCLE training fallback"];
 explain [label="Group / feature SHAP\nTop 10 or 20 and per-pathway direction\nWaterfall + filters\nIntegrated Gradients + completeness check"];
 mc [label="Optional 30-pass MC dropout\nPrivate model copy; separate mean / SD\nUncalibrated draw percentiles\nNo clinical trust badge"];
 bio [label="Supporting biology / metadata\nExact-ID cancer type / subtype\nDGIdb + CRISPR cross-check\nNot drug-response confirmation"];
 report [label="Comparison analysis / rankings / theme-aware plots\nOptional saved-test 3D error landscape\nDownloadable PDF + CSV + offline HTML\nFull evidence ZIP + glossary"];
 research [label="OFFLINE RESEARCH EXPERIMENTS\nAll saved test pairs: deterministic vs 30 MC draws\nFresh GDSC-only and CCLE-only FNNs: linked cell splits\nValidation-selected blend; empirical interval coverage\nRepeated 5x10 CV runner: full plan pending",fillcolor="#fff0d4",style="rounded,filled,dashed"];
 tools [label="Executable research tools\nExpression CSV + GMT to ssGSEA + provenance\nDiffRank + pathway U-test / effect size / FDR\nMutation / CNV gene-set pathway overlap + FDR\nSaved FNN / XGBoost / blend predictions\nExact-ID Sanger lookup with local fallback"];
 future [label="NOT IMPLEMENTED AS CLINICAL FEATURES\nFull multimodal patient-to-IC50 pipeline\nIndependent live Sanger endpoint verification\nIndependent clinical / hosted production validation",fillcolor="#ffe8e3",style="rounded,filled,dashed"];
 user -> tools;tools -> report;
 user -> route;data -> route;route -> gdsc;route -> ccle;gdsc -> pred;ccle -> pred;data -> obs;pred -> refs;obs -> refs;pred -> explain;route -> mc;pred -> report;obs -> report;refs -> report;explain -> report;mc -> report;bio -> report;data -> research [style=dashed];research -> report [style=dashed];research -> future [style=dashed];
}'''
def main():
 manifest=ROOT/'ARCHITECTURE_DIAGRAMS_MANIFEST.json'
 if '--check' in sys.argv:
  if not manifest.is_file() or json.loads(manifest.read_text())['source_sha256']!=hashes():raise SystemExit('Architecture snapshot stale: run scripts/update_architecture_diagrams.py')
  print('Architecture source snapshot is current.');return
 dot=shutil.which('dot')
 if not dot:raise RuntimeError('Graphviz dot is required to render SVG/PNG')
 for name,source in [('BASE_PAPER_ARCHITECTURE',BASE),('CURRENT_PROJECT_ARCHITECTURE',CURRENT)]:
  path=ROOT/(name+'.dot');path.write_text(source,encoding='utf-8')
  for kind in ('svg','png'):subprocess.run([dot,'-T'+kind,str(path),'-o',str(ROOT/(name+'.'+kind))],check=True)
  dark=source.replace('bgcolor="#f7fafc"','bgcolor="#071925",fontcolor="#e6f5ff",fontname="Arial"')
  dark=dark.replace('fillcolor="#e3f2f2"','fillcolor="#143447",fontcolor="#e6f5ff"').replace('color="#357985"','color="#52bdb3"')
  dark=dark.replace('fillcolor="#c8e9e5"','fillcolor="#18564f"').replace('fillcolor="#fff0d4"','fillcolor="#514329"').replace('fillcolor="#ffe8e3"','fillcolor="#543337"')
  dark=dark.replace('edge [color="#547582"','edge [fontcolor="#b7d8e8",color="#79a8bc"').replace('edge [color="#547582"','edge [fontcolor="#b7d8e8",color="#79a8bc"')
  dark_path=ROOT/(name+'_DARK.dot');dark_path.write_text(dark,encoding='utf-8')
  for kind in ('svg','png'):subprocess.run([dot,'-T'+kind,str(dark_path),'-o',str(ROOT/(name+'_DARK.'+kind))],check=True)
 manifest.write_text(json.dumps({'source_sha256':hashes(),'maintenance':'Regenerate after architecture changes; --check flags watched-code drift. Human review is needed for conceptual changes.','paper':'Drug_Sensitivity_Prediction.pdf'},indent=2),encoding='utf-8')
 print('Generated both root-folder architecture diagrams (SVG/PNG/DOT).')
if __name__=='__main__':main()

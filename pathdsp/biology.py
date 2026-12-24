"""Separate statistical estimates, assay observations and biological cross-checks."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,math
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
LIMIT='Gene knockout is not drug inhibition. These scores do not validate predicted IC50, drug efficacy or patient benefit.'
COLUMNS=['gene','reported_interaction_types','annotation_sources','gene_effect','dependency_probability']

def evidence_origin_table(summary):
    labels={'prediction_origin':'Model estimate','measurement_evidence':'Measured assay response',
            'biological_crosscheck_status':'Supporting biological context',
            'biological_crosscheck_genes':'Genes with matched screening scores',
            'biological_validation_status':'Biological validation status',
            'biological_crosscheck_limit':'Interpretation limits','crispr_model_id':'Matched screening model'}
    return pd.DataFrame([{'Aspect':labels.get(key,key),'Evidence':value} for key,value in summary.items()])

def readable_crosscheck(table):
    return table.rename(columns={'gene':'Gene','reported_interaction_types':'Reported relationship (if supplied)',
        'annotation_sources':'Annotation sources','gene_effect':'CRISPR gene effect',
        'dependency_probability':'Gene dependency probability'})

def merge_crosscheck(annotations,effects,probabilities):
    rows=[]
    for gene,group in annotations.groupby('gene_name',sort=True):
        effect=effects.get(gene,float('nan'));probability=probabilities.get(gene,float('nan'))
        effect=float(effect);probability=float(probability)
        if not math.isfinite(effect) and not math.isfinite(probability):continue
        rows.append({'gene':gene,
            'reported_interaction_types':'; '.join(sorted(set(group.interaction_types.dropna().astype(str))-{''})),
            'annotation_sources':'; '.join(sorted(set(group.interaction_source_db_name.dropna().astype(str))-{''})),
            'gene_effect':effect if math.isfinite(effect) else None,
            'dependency_probability':probability if math.isfinite(probability) else None})
    return pd.DataFrame(rows,columns=COLUMNS)

def _sha256_matches_text_safe(file_path: Path, expected: str | None) -> bool:
    if not expected:
        return False
    raw = file_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True
    if file_path.suffix.lower() in {'.csv', '.tsv', '.json', '.txt'}:
        lf = raw.replace(b'\r\n', b'\n')
        if hashlib.sha256(lf).hexdigest() == expected:
            return True
        if hashlib.sha256(lf.replace(b'\n', b'\r\n')).hexdigest() == expected:
            return True
    return False

@lru_cache(maxsize=1)
def _packaged():
    folder=ROOT/'app_data/biology'
    provenance=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
    for name,expected in provenance['packaged_sha256'].items():
        if not _sha256_matches_text_safe(folder/name,expected):
            raise ValueError('Biological evidence package integrity check failed')
    annotations_path=ROOT/'app_data/drug_gene_evidence.csv'
    if not _sha256_matches_text_safe(annotations_path,provenance['source_sha256']['drug_gene_evidence.csv']):
        raise ValueError('Drug–gene annotations differ from the packaged cross-check source')
    return (pd.read_csv(folder/'cell_model_mapping.csv').fillna('').set_index('cell_id').crispr_model_id.to_dict(),
            pd.read_csv(folder/'gene_effect.csv.gz',index_col=0),
            pd.read_csv(folder/'dependency_probability.csv.gz',index_col=0),
            pd.read_csv(annotations_path).fillna(''))

def biological_evidence(drug,cell,observed=None):
    summary={
        'prediction_origin':'Biologically informed statistical model estimate from chemistry and precomputed pathway/omics features; not an experimental measurement.',
        'measurement_evidence':'Exact drug–cell assay response present in supplied data; development/evaluation scope must still be checked.' if observed is not None and math.isfinite(float(observed)) else 'No exact drug–cell assay response supplied.',
        'biological_crosscheck_status':'Unavailable',
        'biological_crosscheck_genes':0,
        'biological_validation_status':'Not established: target annotations and CRISPR scores do not confirm this drug response or mechanism.',
        'biological_crosscheck_limit':LIMIT,
    }
    empty=pd.DataFrame(columns=COLUMNS)
    try:
        mapping,effects,probabilities,annotations=_packaged()
    except (OSError,ValueError,KeyError) as exc:
        summary['biological_crosscheck_status']='Evidence package unavailable or failed validation; model estimate unchanged.'
        return summary,empty
    model=mapping.get(str(cell).strip(),'')
    summary['crispr_model_id']=model or 'Unmapped'
    matches=annotations.loc[annotations.catalogue_drug.str.casefold().eq(str(drug).strip().casefold())]
    if not model or (model not in effects.index and model not in probabilities.index):
        summary['biological_crosscheck_status']='No exact mapped CRISPR screening row for this cell line.'
        return summary,empty
    table=merge_crosscheck(matches,effects.loc[model] if model in effects.index else {},probabilities.loc[model] if model in probabilities.index else {})
    summary['biological_crosscheck_genes']=len(table)
    summary['biological_crosscheck_status']='Supporting drug-associated-gene/CRISPR overlap; not a validation of the drug prediction.' if len(table) else 'No exact drug-associated genes with CRISPR scores in this cell line.'
    return summary,table

def show_biological_evidence(drug,cell,observed=None):
    import streamlit as st
    summary,table=biological_evidence(drug,cell,observed)
    measured=observed is not None and math.isfinite(float(observed))
    origins=st.columns(3)
    origins[0].markdown('**📈 Model estimate**')
    origins[0].caption('Computed from drug and cell-line features; not a new laboratory measurement.')
    origins[1].markdown('**🧫 Existing assay measurement**')
    origins[1].caption('Exact-pair record available in supplied data.' if measured else 'No exact-pair measurement supplied.')
    origins[2].markdown('**🧬 Supporting biological context**')
    origins[2].caption(f'{len(table)} associated genes with matched CRISPR scores; not drug-response confirmation.' if len(table) else 'No matched drug-associated-gene screening scores available.')
    st.caption('No new experiment was performed. Biological confirmation of this drug response is not established; open the evidence section for sources and limitations.')
    with st.expander('🧪 Evidence origin & biological cross-check'):
        st.markdown('**Model estimate:** '+summary['prediction_origin'])
        st.markdown('**Measured assay:** '+summary['measurement_evidence'])
        st.markdown('**Supporting biology:** '+summary['biological_crosscheck_status'])
        st.caption(LIMIT+' Dependency probability is a gene-dependency score, not the probability that a drug works. No drug-sensitive/resistant classification is derived from CRISPR.')
        if not table.empty:
            st.dataframe(readable_crosscheck(table),hide_index=True,width='stretch')
            st.download_button('Download biological cross-check',table.to_csv(index=False),'biological_crosscheck.csv','text/csv',key='biology_'+str(drug)+'_'+str(cell))
        st.caption('Sources: packaged DGIdb associations and supplied processed DepMap CRISPR screens; exact identifier/gene matches only. Release provenance is retained locally; no live lookup is required.')
    return summary,table

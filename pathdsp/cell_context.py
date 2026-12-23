"""Traceable cell-line disease annotations; never inferred drug indications."""
from pathlib import Path
from functools import lru_cache
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
FIELDS=('cell_line_name','cancer_lineage','cancer_type','cancer_subtype','oncotree_code')

def build_annotations(models, cells):
    columns={'CellLineName':'cell_line_name','OncotreeLineage':'cancer_lineage',
             'OncotreePrimaryDisease':'cancer_type','OncotreeSubtype':'cancer_subtype',
             'OncotreeCode':'oncotree_code'}
    records=[]
    models=models.fillna('')
    for cell in sorted(set(cells)):
        source_key='ModelID' if cell.startswith('ACH-') else 'SangerModelID'
        matches=models.loc[models[source_key].astype(str).str.strip().eq(cell),list(columns)].drop_duplicates()
        row={'cell_id':cell,**{field:'Unavailable' for field in FIELDS}}
        if len(matches)==1:
            row.update({target:str(matches.iloc[0][key]).strip() or 'Unavailable' for key,target in columns.items()})
            row['annotation_status']='Exact supplied identifier match'
        else:
            row['annotation_status']='Conflicting source annotations' if len(matches)>1 else 'No exact supplied identifier match'
        row['annotation_source']='Supplied DepMap Model.csv; '+source_key
        records.append(row)
    return pd.DataFrame(records)

@lru_cache(maxsize=1)
def annotation_catalogue():
    path=ROOT/'app_data/cell_annotations.csv'
    if not path.is_file():
        return {}
    table=pd.read_csv(path,dtype=str).fillna('Unavailable')
    if table.cell_id.duplicated().any():
        raise ValueError('Duplicate cell annotation identifiers.')
    return table.set_index('cell_id').to_dict('index')

def cell_annotation(cell):
    record=annotation_catalogue().get(str(cell).strip())
    return dict(record) if record else {**{field:'Unavailable' for field in FIELDS},
        'annotation_status':'No packaged exact identifier match','annotation_source':'Unavailable'}

def cell_search_blob(cell):
    """Build a casefolded searchable text string covering ID, name, tissue/lineage, disease, subtype, and OncoTree code."""
    cell_id=str(cell).strip()
    data=cell_annotation(cell_id)
    parts=[cell_id]
    for field in FIELDS:
        val=str(data.get(field,'')).strip()
        if val and val.casefold()!='unavailable':
            parts.append(val)
    return ' '.join(parts).casefold()

def cell_display_label(cell):
    """Human-readable label for dropdowns while preserving the raw cell ID as the underlying option value."""
    cell_id=str(cell).strip()
    data=cell_annotation(cell_id)
    name=str(data.get('cell_line_name','')).strip()
    lineage=str(data.get('cancer_lineage','')).strip()
    ctype=str(data.get('cancer_type','')).strip()
    meta_bits=[]
    if lineage and lineage.casefold()!='unavailable':
        meta_bits.append(lineage)
    if ctype and ctype.casefold()!='unavailable' and ctype.casefold()!=lineage.casefold():
        meta_bits.append(ctype)
    name_part=f' · {name}' if (name and name.casefold()!='unavailable' and name.casefold()!=cell_id.casefold()) else ''
    context_part=f" ({' · '.join(meta_bits)})" if meta_bits else ''
    return f'{cell_id}{name_part}{context_part}'

def available_cancer_lineages(cells):
    """Return sorted distinct cancer tissue/lineage labels present across the given cell IDs."""
    found=set()
    for cell in cells:
        val=str(cell_annotation(cell).get('cancer_lineage','')).strip()
        if val and val.casefold()!='unavailable':
            found.add(val)
    return sorted(found,key=str.casefold)

def available_cancer_types(cells, lineage=None):
    """Return sorted distinct cancer disease types present across the given cell IDs (optionally scoped to one lineage)."""
    target_lineage=str(lineage).strip().casefold() if lineage else ''
    found=set()
    for cell in cells:
        data=cell_annotation(cell)
        if target_lineage and target_lineage not in ('all','all tissues','all cancer tissues'):
            if str(data.get('cancer_lineage','')).strip().casefold()!=target_lineage:
                continue
        val=str(data.get('cancer_type','')).strip()
        if val and val.casefold()!='unavailable':
            found.add(val)
    return sorted(found,key=str.casefold)

def filter_cells_by_cancer(cells, *, lineage='All', cancer_type='All', query=''):
    """Filter cell IDs by tissue/lineage, disease type, and/or multi-token keyword across all annotations."""
    lin_key=str(lineage or '').strip().casefold()
    type_key=str(cancer_type or '').strip().casefold()
    tokens=[tok for tok in str(query or '').strip().casefold().split() if tok]
    use_lin=bool(lin_key) and lin_key not in ('all','all tissues','all cancer tissues')
    use_type=bool(type_key) and type_key not in ('all','all cancer types')
    matched=[]
    for cell in cells:
        data=cell_annotation(cell)
        if use_lin and str(data.get('cancer_lineage','')).strip().casefold()!=lin_key:
            continue
        if use_type and str(data.get('cancer_type','')).strip().casefold()!=type_key:
            continue
        if tokens:
            blob=cell_search_blob(cell)
            if not all(tok in blob for tok in tokens):
                continue
        matched.append(cell)
    return sorted(matched,key=str.casefold)

def show_cell_context(cell):
    import streamlit as st
    data=cell_annotation(cell)
    st.markdown('##### 🧬 Cell-line cancer context')
    cols=st.columns(3)
    for col,label,key in zip(cols,('Lineage / tissue','Disease type','Subtype'),('cancer_lineage','cancer_type','cancer_subtype')):
        col.markdown('**'+label+'**')
        col.write(data[key])
    st.caption(f"{data['cell_line_name']} · {data['annotation_status']}. Annotation describes this cell line's recorded origin, not a patient diagnosis or an approved indication for the selected drug.")

def relative_response_label(zscore):
    import math
    if zscore is None or not math.isfinite(float(zscore)):
        return 'Unavailable: no valid relative reference'
    if zscore<0:return 'Relatively sensitive · below same-drug reference mean'
    if zscore>0:return 'Relatively resistant · above same-drug reference mean'
    return 'At the same-drug reference mean'

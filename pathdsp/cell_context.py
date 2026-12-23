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

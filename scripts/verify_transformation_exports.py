"""Verify serving/evaluation agreement and produce a complete evidence export."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib,json,zipfile
from io import BytesIO
from pathdsp.inference import dataset_resource,model_resource,predict_pairs
from pathdsp.interface import resolve_catalogue_pair
from pathdsp.evaluation import build_evaluation,render_report,evidence_zip

ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/transformation'
bundles={name:dataset_resource(name) for name in ('GDSC','CCLE')}
model,metadata,_=model_resource();results=[]
for drug,cell in [('5-Fluorouracil','SIDM00003'),('Erlotinib','ACH-000021'),('Afatinib','ACH-000681')]:
    source,bundle=resolve_catalogue_pair(bundles,drug,cell)
    payload=build_evaluation(bundle,model,metadata,drug,cell)
    selected=payload['tables']['selected_pair'].iloc[0]
    serving=predict_pairs(source,[(drug,cell)])['results'][0]
    assert abs(float(selected.predicted_neglog10_ic50)-serving['predicted_neglog10_ic50'])<1e-5
    assert abs(payload['context']['group_shap_additivity_residual'])<1e-4
    assert 'patient_health_status' not in payload['tables']['cell_line_drug_rankings']
    html=render_report(payload)
    for heading in ('Metrics, audit evidence and reproducibility','Overview · research workflow','Methods · scientific design'):
        assert heading.encode() not in html
    assert b'Research validation findings' in html
    archive=evidence_zip(payload,html)
    with zipfile.ZipFile(BytesIO(archive)) as z:
        assert z.testzip() is None
        count=len(z.namelist())
    result={'drug':drug,'cell':cell,'source':source,'predicted':float(selected.predicted_neglog10_ic50),
        'html_bytes':len(html),'zip_bytes':len(archive),'zip_entries':count,'table_count':len(payload['tables']),
        'shap_additivity_residual':payload['context']['group_shap_additivity_residual']}
    results.append(result)
    if drug=='Afatinib':
        (out/'pathdsp_evaluation_report.html').write_bytes(html)
        (out/'pathdsp_evaluation_evidence.zip').write_bytes(archive)
(out/'export_verification.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))

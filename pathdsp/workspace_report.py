"""Capture generated session results without executing analysis that was never requested."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from html import escape
import base64
import re
from .section_content import OVERVIEW_CARDS, OVERVIEW_BLOCKS, METHODS_SCIENCE
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def record_output(state, section, tables, context=None, text=None):
    context=context or {}
    digest=hashlib.sha256(json.dumps(context,sort_keys=True,default=str).encode())
    for name,table in sorted(tables.items()):
        digest.update(name.encode());digest.update(table.to_csv(index=False).encode())
    key=section+'_'+digest.hexdigest()[:12]
    state.setdefault('workspace_outputs',{})[key]={'section':section,'context':context,
        'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'tables':{name:table.copy(deep=True) for name,table in tables.items()},'text':text or ''}


def attach_workspace_outputs(payload, snapshots, calculator=None):
    records=[];sections=set()
    for key,snapshot in snapshots.items():
        sections.add(snapshot['section'])
        for name,table in snapshot['tables'].items():
            payload['tables']['workspace_'+key+'_'+name]=table.copy(deep=True)
        records.append({name:snapshot[name] for name in ('section','context','generated_at_utc','text')})
    if calculator is not None:
        from .ic50 import concentration_comparison
        payload['tables']['workspace_ic50_calculator']=pd.DataFrame([concentration_comparison(*calculator)])
    payload['workspace_results']=records
    payload['tables']['workspace_section_coverage']=pd.DataFrame([
        {'Section':'Overview','Included':'Research workflow, local illustrative animation and interpretation limits'},
        {'Section':'Predict','Included':'All recorded session predictions, batches, reference bands, cell rankings and optional dropout diagnostics' if sections & {'predict','batch','comparison','cell_ranking','quartiles','uncertainty'} else 'No prediction/batch was generated in this session; selected-pair evaluation is included separately'},
        {'Section':'Evaluation','Included':'Selected pair, full rankings, local explanations, all saved validation tables and figures, cursor-enabled charts'},
        {'Section':'Explainability','Included':'All recorded session SHAP results, plus selected-pair and saved global SHAP evidence' if 'explainability' in sections else 'Selected-pair and global SHAP evidence included; no separate Explainability-page result generated in this session'},
        {'Section':'Methods','Included':'Architecture, active training recipe, preprocessing, RWR, validation design and model metadata; deployment/run instructions excluded'},
    ])


def full_table_download(name,table):
    """All rows remain inside the HTML; avoid creating millions of DOM cells."""
    encoded=base64.b64encode(table.to_csv(index=False).encode('utf-8')).decode('ascii')
    preview=table.head(25)
    return (f'<details data-full-table="{escape(name,quote=True)}"><summary>{escape(name)} · {len(table):,} rows × {len(table.columns):,} columns</summary>'
        f'<a download="{escape(name)}.csv" href="data:text/csv;charset=utf-8;base64,{encoded}">Download complete embedded CSV · {len(table):,} rows</a>'
        f'<p>Preview: {len(preview):,} rows. Browse all rows below or download the complete embedded CSV.</p>'
        f'<button type="button" data-table-step="-1" disabled>Previous rows</button> '
        f'<button type="button" data-table-step="1" {"disabled" if len(table)<=25 else ""}>Next rows</button> '
        f'<output data-table-status>Rows 1–{len(preview):,} of {len(table):,}</output>'
        f'<div class="scroll">{preview.to_html(index=False,na_rep="Unavailable",escape=True)}</div></details>')



def markdown_science(text):
    """Escape source text before adding a small set of scientific-document styles."""
    lines=[]
    for line in text.splitlines():
        safe=escape(line)
        safe=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',safe)
        safe=re.sub(r'`([^`]+)`',r'<code>\1</code>',safe)
        if line.startswith('### '):lines.append('<h3>'+safe[4:]+'</h3>')
        elif line.startswith('## '):lines.append('<h3>'+safe[3:]+'</h3>')
        elif line.startswith('# '):lines.append('<h3>'+safe[2:]+'</h3>')
        elif line.strip():lines.append('<p>'+safe+'</p>')
    return '\n'.join(lines)

def section_content(payload):
    from .biology import biological_evidence,evidence_origin_table,readable_crosscheck
    context=payload.get('context',{})
    biology_summary,biology_table=biological_evidence(context.get('drug',''),context.get('cell',''))
    if 'biological_evidence_origin' in payload.get('tables',{}):
        biology_summary=payload['tables']['biological_evidence_origin'].iloc[0].to_dict()
        biology_table=payload['tables']['biological_crosscheck']
    """Report scientific content from all five sections, excluding deployment steps."""
    parts=['<h2>Generated session evidence</h2><p>Each result retains its pair, source and model identity. Complete tables are embedded below and included in the evidence ZIP.</p>']
    from .glossary import glossary_table
    from .cell_context import cell_annotation
    cell=payload.get('context',{}).get('cell','')
    parts+=['<h2>🧬 Cell-line cancer context</h2>',
            '<p>Recorded cell-line origin; not a patient diagnosis or a drug indication. Missing subtypes are not inferred.</p>',
            pd.DataFrame([{'cell':cell,**cell_annotation(cell)}]).to_html(index=False,escape=True),
            '<h2>📖 Model & glossary</h2>',glossary_table().to_html(index=False,escape=True)]
    parts+=['<h2>🧪 Evidence origin & biological cross-check</h2>',
            evidence_origin_table(biology_summary).to_html(index=False,escape=True),
            '<p>CRISPR gene-knockout screens and reported drug–gene associations are supporting context. They do not establish drug IC50, a causal drug-response mechanism or patient benefit. Missing observations remain missing.</p>',
            readable_crosscheck(biology_table).to_html(index=False,escape=True,na_rep='Unavailable')]
    from .project_scope import future_scope_table,paper_coverage_table,enhancement_table
    from .project_brief import PROJECT_BRIEF,evaluation_scope_table
    parts+=['<h2>Project purpose and evaluation designs</h2>',markdown_science(PROJECT_BRIEF),evaluation_scope_table().to_html(index=False,escape=True)]
    parts+=['<h2>🧩 Platform additions and evidence limits</h2>',enhancement_table().to_html(index=False,escape=True)]
    parts+=['<h2>🛠️ Research tools and remaining validation requirements</h2>',future_scope_table().to_html(index=False,escape=True),
            '<h2>📋 Base-paper reproduction coverage</h2>',paper_coverage_table().to_html(index=False,escape=True)]
    for result in payload.get('workspace_results',[]):
        parts.append('<details><summary>'+escape(result['section'])+' · '+escape(result['generated_at_utc'])+'</summary><pre>'+escape(json.dumps(result['context'],indent=2,default=str))+'</pre><pre>'+escape(result['text'])+'</pre></details>')
    guide=ROOT/'SHAP_INTERPRETATION_GUIDE.md'
    if guide.is_file():
        parts.append('<h2>Explainability · complete interpretation guide</h2>'+markdown_science(guide.read_text(encoding='utf-8')))
    research_readme=ROOT/'research/validation-20261030/README.md'
    if research_readme.is_file():
        parts.append('<h2>Research validation findings</h2>'+markdown_science(research_readme.read_text()))
    candidate_table=payload.get('tables',{}).get('research_ccle_candidate_comparison')
    if candidate_table is not None:
        parts.append('<h3>CCLE held-out cell-line model comparison</h3><p>The joint candidate trained on other CCLE cell lines. This is a within-CCLE held-out comparison, distinct from the historical GDSC-only external score.</p>'+candidate_table.to_html(index=False,escape=True))
    for name,audit in payload.get('audits',{}).items():
        if name.startswith('transformation_'):
            parts.append('<details><summary>'+escape(name.replace('_',' '))+'</summary><pre>'+escape(json.dumps(audit,indent=2))+'</pre></details>')
    return '\n'.join(parts)


TABLE_PAGER_SCRIPT=r"""
<script>
(function(){
 function parseCSV(text){
  const rows=[];let row=[],field='',quoted=false;
  for(let index=0;index<text.length;index++){
   const char=text[index];
   if(char==='"'){
    if(quoted&&text[index+1]==='"'){field+='"';index++}else{quoted=!quoted}
   }else if(char===','&&!quoted){row.push(field);field=''}
   else if((char==='\n'||char==='\r')&&!quoted){
    if(char==='\r'&&text[index+1]==='\n')index++;
    row.push(field);rows.push(row);row=[];field='';
   }else{field+=char}
  }
  if(field.length||row.length){row.push(field);rows.push(row)}
  return rows;
 }
 document.addEventListener('click',event=>{
  const button=event.target.closest('[data-table-step]');if(!button)return;
  const details=button.closest('[data-full-table]');
  if(!details._csvRows){
   const encoded=details.querySelector('a[download]').href.split('base64,',2)[1];
   const bytes=Uint8Array.from(atob(encoded),char=>char.charCodeAt(0));
   details._csvRows=parseCSV(new TextDecoder('utf-8').decode(bytes)).slice(1);details._page=0;
  }
  const rows=details._csvRows,total=rows.length,last=Math.max(0,Math.ceil(total/25)-1);
  details._page=Math.max(0,Math.min(last,details._page+Number(button.dataset.tableStep)));
  const start=details._page*25,end=Math.min(total,start+25),body=details.querySelector('tbody');body.replaceChildren();
  for(const values of rows.slice(start,end)){
   const tr=document.createElement('tr');for(const value of values){const td=document.createElement('td');td.textContent=value;tr.appendChild(td)}body.appendChild(tr);
  }
  details.querySelector('[data-table-status]').textContent='Rows '+(total?start+1:0)+'–'+end+' of '+total;
  details.querySelector('[data-table-step="-1"]').disabled=details._page===0;
  details.querySelector('[data-table-step="1"]').disabled=details._page===last;
 });
})();
</script>"""

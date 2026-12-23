"""Build descriptive scene assets from supplied data, without changing model inputs."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pathdsp.inference import dataset_resource

root=Path(__file__).resolve().parents[1]
bundles=[dataset_resource(name) for name in ('GDSC','CCLE')]
features=np.concatenate([b.cell_features for b in bundles])
pca=PCA(n_components=3,svd_solver='full')
embedding=pca.fit_transform(StandardScaler().fit_transform(features))
embedding=embedding/np.max(np.abs(embedding),axis=0)*150
atlas=[];i=0
for bundle in bundles:
    for cell in bundle.cell_ids:
        atlas.append({'id':cell,'source':bundle.name,'xyz':embedding[i].round(3).tolist()});i+=1
compound=json.loads((root/'app_data/structures/Afatinib.json').read_text())['PC_Compounds'][0]
coords=compound['coords'][0];conf=coords['conformers'][0]
xyz=np.column_stack([conf['x'],conf['y'],conf['z']]);xyz-=xyz.mean(axis=0);xyz*=155/np.max(np.linalg.norm(xyz,axis=1))
indices={aid:i for i,aid in enumerate(coords['aid'])};elements=dict(zip(compound['atoms']['aid'],compound['atoms']['element']))
molecule={'cid':compound['id']['id']['cid'],'name':'Afatinib',
    'atoms':[{'xyz':pos.round(3).tolist(),'element':elements[aid]} for aid,pos in zip(coords['aid'],xyz)],
    'bonds':[[indices[a],indices[b]] for a,b in zip(compound['bonds']['aid1'],compound['bonds']['aid2'])]}
evidence=pd.read_csv(root/'app_data/drug_gene_evidence.csv').fillna('')
evidence=evidence[evidence.catalogue_drug.eq('Afatinib')]
genes=[{'name':gene,'sources':sorted(group.interaction_source_db_name.unique().tolist())} for gene,group in evidence.groupby('gene_name')]
heldout=pd.read_csv(root/'outputs/holdout_predictions.csv').sample(240,random_state=42)
values=heldout[['actual_neglog10_ic50','predicted_neglog10_ic50']].to_numpy();center=values.mean(axis=0)
values=(values-center)*55
evaluation=[{'xyz':[float(x),float(-y),float((x-y)*.18)],'drug':str(row.drug),'cell':str(row.cell)} for (x,y),row in zip(values,heldout.itertuples())]
data={'atlas':atlas,'atlas_metadata':{'method':'PCA of standardized 579 precomputed cell pathway features across all 797 catalogue cells; descriptive visualization only, not a training transform','explained_variance_ratio':pca.explained_variance_ratio_.round(5).tolist()},
      'molecule':molecule,'network':{'drug':'Afatinib','genes':genes,'source':'User-supplied DGIdb 5.0.13, September 2026; reported drug–gene associations, not gene–gene interactions'},
      'evaluation':evaluation}
(root/'ui/scene_data.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf-8')
print('Packaged',len(atlas),'real cell profiles,',len(molecule['atoms']),'atoms,',len(genes),'annotated genes and',len(evaluation),'held-out plot points')

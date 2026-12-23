"""Export prepared features without model weights for a portable Colab experiment."""
from pathlib import Path
import sys, argparse, hashlib, json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pathdsp.data import build_dataset

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['GDSC','CCLE'],default='GDSC')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise ValueError('Output already exists')
    b=build_dataset(a.source)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,X=b.X,y=b.y,drug=b.meta.drug.astype(str).to_numpy(dtype=str),cell=b.meta.cell.astype(str).to_numpy(dtype=str),feature_names=np.array(b.feature_names,dtype=str))
    a.output.with_suffix('.json').write_text(json.dumps(dict(source=a.source,rows=len(b.y),features=len(b.feature_names),target='-log10(IC50)',input_archive_sha256=hashlib.sha256((ROOT/'app_data/pathdsp_core.zip').read_bytes()).hexdigest(),npz_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print(a.output, len(b.y), 'rows')

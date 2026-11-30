"""BiteNet-I explicit metal-class coordinates; no benchmark scoring here."""
import sys,subprocess
import os
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import multimetal_tasks as runner
MODEL='BiteNet-I';SLUG='bitenet';GPU=False
PYTHON=os.environ.get("BITENET_PYTHON", sys.executable)
ROOT=Path(os.environ.get("BITENET_HOME", Path(__file__).resolve().parents[3] / "upstream/BiteNetIon"))
INFERENCE_VERSION='bitenet_upstream_v1'
NATIVE={'CA','CO','CU','FE','FE2','K','MG','MN','NA','NI','ZN'}
def element(c):return 'FE' if c=='FE2' else c
SUPPORTED=sorted({element(c) for c in NATIVE})
SCORE='native_site_probability';RANK='descending native site probability'
FILTER='retain explicit metal element classes; exclude generic charge, anion and ACT classes; no gold-dependent filtering or added NMS'
def classes(metal,policy):return ['all']
@lru_cache(maxsize=1)
def provenance():
    return {'source_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'weights_sha256':runner.sha(ROOT/'res/checkpoints/protein-ion/best.h5'),'source_sha256':runner.sha(ROOT/'bitenet/bitenet.py'),'parameters':'protein-ion official defaults; static PDB CPU'}
def predict(task,work):
    import numpy as np
    # Project adapter folder has the same name as the upstream package.
    sys.path.insert(0,str(ROOT))
    from bitenet import BiteNet
    model=BiteNet('protein-ion')
    values,labels,residues=model.predict_single(task['input_pdb'])
    predictions=[]
    if values is None:return predictions
    for i,(value,label) in enumerate(zip(values,labels)):
        label=str(label)
        if label not in NATIVE:continue
        value=np.asarray(value,dtype=float)
        if value.shape!=(4,) or not np.isfinite(value).all():raise ValueError('invalid native coordinate row')
        predictions.append({'xyz':value[1:].tolist(),'score':float(value[0]),'metal':label,'residues':[] if residues is None else list(map(str,residues[i])),'metadata':{'native_order':i+1}})
    return predictions
if __name__=='__main__':runner.main(sys.modules[__name__])

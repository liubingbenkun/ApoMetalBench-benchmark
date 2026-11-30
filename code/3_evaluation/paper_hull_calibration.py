"""Independent-holo and displacement checks for the fixed 3-A atom identity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import evaluation as ev
import site_definition_revision as sr
from site_ca_comparison import alternate_atoms

OUT=ev.PROJECT/'data/analysis/v3_donor_hull_3A/paper_refresh_20260911/calibration'
TOLERANCES=(2.,2.5,3.,3.5,4.)

def process(task):
    row,regions,alternate=task
    base={k:row[k] for k in ('site_id','site_family_id','metal','in_nr30')}
    base['split']='calibration' if ev._is_calibration_site(row['site_family_id']) else 'validation'
    points=[];errors=[]
    identities=json.loads(row['donor_atom_identities_json'])
    directions=ev._calibration_directions()
    datasets=[]
    for r in regions:
        if r['status']!='ok':continue
        vertices=np.asarray(json.loads(r['vertices_json']))
        if r['state']=='holo':
            point=np.asarray([row['gold_evaluation_'+k] for k in 'xyz'])
            datasets.append(('representative_holo',vertices,point))
    if alternate:
        try:
            named,point=alternate_atoms(alternate,{p for p,_,_ in identities})
            vertices=sr.vertices_for(named,identities)
            if np.linalg.norm(vertices-point,axis=1).min()>12:raise ValueError('alternate_site_image_inconsistent')
            datasets.append(('independent_holo',vertices,point))
        except Exception as ex:errors.append({**base,'error':str(ex),'stage':'independent_holo'})
    for state,vertices,point in datasets:
        points.append({**base,'state':state,'kind':'observed_metal','distance':sr.hull_distance(point,vertices)})
        for radius in (3.,5.,8.,12.):
            for direction in directions:
                points.append({**base,'state':state,'kind':f'displaced_{radius:g}A',
                               'distance':sr.hull_distance(point+radius*direction,vertices)})
    return points,errors

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():return
    g=ev.load_gold();g=g[g.evaluation_identity_selected].copy()
    obs=pd.read_parquet(ev.OBSERVATIONS_PATH)
    obs=obs[obs.qc_pass.astype(bool)].sort_values(['observation_rank','entry_key'])
    hulls=pd.read_parquet(ev.OUTPUT_DIR/'gold/donor_hulls.parquet')
    regionmap={k:v.to_dict('records') for k,v in hulls.groupby('site_id')}
    obsmap={k:v for k,v in obs.groupby('site_id')}
    tasks=[]
    for row in g.to_dict('records'):
        candidates=obsmap.get(row['site_id'])
        alternate=None
        if candidates is not None:
            candidates=candidates[candidates.pdb_id.ne(row['pdb_id'])]
            if len(candidates):
                alternate=candidates.iloc[0].to_dict();alternate['uniprot_accession']=row['uniprot_accession']
        tasks.append((row,regionmap[row['site_id']],alternate))
    rows=[];errors=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for n,(p,e) in enumerate(pool.map(process,tasks),1):
            rows.extend(p);errors.extend(e)
            if n%100==0:ev.atomic_json(OUT/'progress.json',dict(stage='running',completed=n,total=len(tasks),errors=len(errors)))
    frame=pd.DataFrame(rows);ev.atomic_parquet(OUT/'point_distances.parquet',frame)
    summary=[]
    for (state,split,kind),d in frame.groupby(['state','split','kind']):
        for tol in TOLERANCES:
            values=d.assign(hit=d.distance.le(tol+1e-8)).groupby('site_id').hit.mean()
            summary.append(dict(state=state,split=split,kind=kind,tolerance=tol,n_sites=len(values),n_points=len(d),acceptance=values.mean()))
    ev.atomic_csv(OUT/'acceptance.csv',pd.DataFrame(summary))
    ev.atomic_csv(OUT/'unavailable.csv',pd.DataFrame(errors))
    ev.atomic_json(OUT/'manifest.json',dict(status='complete',sites=len(g),independent_holo_sites=frame[frame.state.eq('independent_holo')].site_id.nunique(),
       code_sha256=ev.sha256(Path(__file__)),hull_sha256=ev.sha256(ev.OUTPUT_DIR/'gold/donor_hulls.parquet'),
       tolerances=TOLERANCES,interpretation='Fixed primary tolerance 3A; displaced centers are localization controls, not biological negatives; no model outputs used'))
    ev.atomic_json(OUT/'progress.json',dict(stage='complete',completed=len(tasks),total=len(tasks),errors=len(errors)))
    print('CALIBRATION_COMPLETE',flush=True)

if __name__=='__main__':main()

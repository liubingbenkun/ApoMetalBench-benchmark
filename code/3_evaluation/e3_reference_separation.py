"""E3: distinguish shared experimental reference from resolved apo/holo states."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from tqdm import tqdm
import evaluation as ev
import structure_state_analysis as sa
import site_ca_comparison as cc
import donor_hull_gold as dg

VERSION='e3_repeat_holo_reference_v1'
OUT=ev.PROJECT/'data/analysis/v1/e3_reference_separation_v1'

def analyze(task):
    row,alt=task
    result=sa.analyze_site(row,(6.0,))[0]
    result['analysis_version']=VERSION
    result['split']='calibration' if ev._is_calibration_site(row['site_family_id']) else 'validation'
    result['repeat_status']='unavailable';result['repeat_error']=''
    if alt and result['status']=='ok':
        try:
            gold=np.array([row['gold_evaluation_'+c] for c in 'xyz'])
            holo=sa.canonical_experimental_atoms(row['holo_input_pdb'],row['pdb_id'],row['metal_chain'],row['uniprot_accession'],reference_point=gold)
            pocket={p for p,r in holo.items() if sa.atom_distance_to_point(r,gold)<=6.0}
            other,_=cc.alternate_atoms(alt,pocket)
            positions=sorted(p for p in pocket if p in other and holo[p]['resname']==other[p]['resname'] and 'CA' in holo[p]['atoms'] and 'CA' in other[p]['atoms'])
            if len(positions)<sa.MIN_COMMON_CA:raise ValueError('insufficient_repeat_common_CA')
            rot,trans,ca,_=sa.fit_ca(other,holo,positions)
            names=sa.common_atom_names(holo,other,other,positions)
            aa,count,_=sa.symmetry_aware_all_atom_rmsd(other,holo,names,rot,trans)
            result.update(repeat_status='ok',repeat_holo_all_atom_A=aa,repeat_holo_ca_A=ca,repeat_common_residues=len(positions),repeat_common_atoms=count,repeat_pdb_id=alt['pdb_id'])
        except Exception as exc:result.update(repeat_status='excluded',repeat_error=str(exc))
    return result

def classification(frame,tau):
    f=frame.copy();ah=f.all_atom_rmsd_apo_holo_A;fh=f.all_atom_rmsd_afdb_holo_A;fa=f.all_atom_rmsd_afdb_apo_A
    f['experimental_reference_group']=np.where(ah<=tau,'near_identical','resolved')
    f['af_nearest_experimental_A']=np.minimum(fh,fa)
    f['af_state_class']=np.where(ah<=tau,np.where(np.minimum(fh,fa)<=tau,'near_common_reference','deviates_from_common_reference'),np.where((fh>ah)&(fa>ah),'neither',np.where(fh<fa,'holo_like',np.where(fa<fh,'apo_like','tie'))))
    return f

def main(args):
    out=OUT/('smoke' if args.smoke else 'full');out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise RuntimeError('completed results exist; no overwrite')
    gold=pd.read_parquet(dg.OUT/'gold/evaluation_gold.parquet')
    excluded=gold[gold.gold_status!='ok'][['site_id','gold_status','gold_error']]
    gold=gold[gold.gold_status=='ok'].copy()
    regions=pd.read_parquet(dg.OUT/'gold/donor_hulls.parquet')
    complete=regions.assign(ok=regions.status=='ok').groupby('site_id').ok.sum()
    gold['_complete_states']=gold.site_id.map(complete).fillna(0)
    gold['_green']=gold.qc_tier.eq('green')
    before_dedup=len(gold)
    gold=gold.sort_values(['_complete_states','_green','site_id'],ascending=[False,False,True]).drop_duplicates(['uniprot_accession','metal','canonical_donor_signature']).sort_values(['metal','site_id'])
    merged_observations=before_dedup-len(gold)
    if args.smoke:gold=gold.groupby('metal').head(1)
    obs=pd.read_parquet(ev.OBSERVATIONS_PATH);obs=obs[obs.qc_pass.astype(bool)].sort_values(['observation_rank','entry_key'])
    tasks=[]
    for row in gold.to_dict('records'):
        choices=obs[(obs.site_id==row['site_id'])&(obs.pdb_id!=row['pdb_id'])]
        alt=None
        if len(choices):alt=choices.iloc[0].to_dict();alt['uniprot_accession']=row['uniprot_accession']
        tasks.append((row,alt))
    records=[];start=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(tqdm(pool.map(analyze,tasks),total=len(tasks)),1):
            records.append(r)
            if i%25==0 or i==len(tasks):ev.atomic_json(out/'progress.json',{'status':'running','completed':i,'total':len(tasks),'elapsed_seconds':time.time()-start})
    frame=pd.DataFrame(records)
    ev.atomic_parquet(out/'site_state_rmsd.parquet',frame)
    ev.atomic_csv(out/'gold_exclusions.csv',excluded)
    valid=frame[frame.status=='ok'].copy()
    repeat=valid[(valid.repeat_status=='ok')&(valid.split=='calibration')]
    if not args.smoke and len(repeat)<30:raise RuntimeError('insufficient_independent_holo_calibration')
    if len(repeat)==0:raise RuntimeError('no_repeat_holo_for_threshold')
    thresholds={str(q):float(repeat.repeat_holo_all_atom_A.quantile(q)) for q in [.90,.95,.99]}
    results=[]
    for q,tau in thresholds.items():
        f=classification(valid,tau)
        if q=='0.95':ev.atomic_parquet(out/'state_classification.parquet',f)
        for cohort,b in [('QC_pass',f),('NR30',f[f.in_nr30])]:
            for group,g in b.groupby(['experimental_reference_group','af_state_class']):
                results.append({'quantile':q,'threshold_A':tau,'cohort':cohort,'reference_group':group[0],'af_class':group[1],'sites':len(g),'cohort_sites':len(b),'fraction_of_cohort':len(g)/len(b),'median_AF_nearest_A':g.af_nearest_experimental_A.median(),'median_CA_AF_holo_A':g.ca_rmsd_afdb_holo_A.median()})
    ev.atomic_csv(out/'reference_state_summary.csv',pd.DataFrame(results))
    manifest={'version':VERSION,'scope':'smoke' if args.smoke else 'full','primary_pocket_radius_A':6.,'threshold_source':'calibration-family repeat-holo all-atom RMSD; primary q95; q90/q99 sensitivity','thresholds_A':thresholds,'threshold_calibration_sites':len(repeat),'input_sites':len(gold),'status_counts':frame.status.value_counts().to_dict(),'repeat_status_counts':frame.repeat_status.value_counts().to_dict(),'definition':'near-identical references use AF nearest distance against repeat-holo q95; resolved references retain holo-like/apo-like/neither; no normalized ratios for near-identical references','source_gold_sha256':ev.sha256(dg.OUT/'gold/evaluation_gold.parquet'),'code_sha256':ev.sha256(Path(__file__)),'elapsed_seconds':time.time()-start}
    manifest['new_identity_merged_observations']=merged_observations
    manifest['representative_selection']='one per accession/metal/new donor signature; most evaluable states, green, stable site_id'
    ev.atomic_json(out/'manifest.json',manifest);ev.atomic_json(out/'progress.json',{'status':'complete','completed':len(tasks),'total':len(tasks)})
    print(json.dumps(manifest,indent=2));print(pd.DataFrame(results).query('quantile == "0.95"').to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=8);main(p.parse_args())

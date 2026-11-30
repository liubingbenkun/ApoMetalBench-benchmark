"""Top-5 paired structural-gap associations; existing predictions only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[2]
OUT = P / 'data/analysis/v3_donor_hull_3A/gap_association'
B = 2000
STATES = ['holo', 'apo', 'afdb']
PANELS = {
    'multimetal': (['AllMetal3D', 'BioMetAll', 'BiteNet-I'], ['CA','CO','CU','FE','K','MG','MN','NA','NI','ZN']),
    'zinc': (['AllMetal3D','BioMetAll','BiteNet-I','MOM2','SuperMetal'], ['ZN']),
}

def ci(frame, column, label):
    if frame.empty:
        return [None, None, None]
    z = frame.groupby('unit')[column].agg(['sum','count'])
    rng = np.random.default_rng(int(hashlib.sha256(label.encode()).hexdigest()[:8],16))
    k = rng.integers(0,len(z),size=(B,len(z)))
    draws = z['sum'].to_numpy()[k].sum(1)/z['count'].to_numpy()[k].sum(1)
    return [float(frame[column].mean()), *np.quantile(draws,[.025,.975]).tolist()]

def row(frame, label, **keys):
    est,lo,hi=ci(frame,'retained',label)
    return dict(**keys,n_holo_success=len(frame),n_clusters=frame.unit.nunique(),
                retention=est,ci_low=lo,ci_high=hi,
                rmsd_median=float(frame.rmsd.median()) if len(frame) else None)

def main():
    if (OUT/'manifest.json').exists():
        raise RuntimeError('Completed analysis exists; do not overwrite')
    mp=P/'data/evaluation/v3_donor_hull_3A/site_level_metrics.parquet'
    cp=P/'data/analysis/v1/e3_reference_separation_v1/full/state_classification.parquet'
    qp=P/'data/processed/v1/apometalbench_qc_pass.csv'
    m=pd.read_parquet(mp); c=pd.read_parquet(cp)
    assert not c.site_id.duplicated().any()
    q=pd.read_csv(qp,keep_default_na=False).set_index('site_id')
    m=m[m.in_nr30 & m.evaluation_status.eq('evaluable')].copy()
    curves=[]; categories=[]; pairs=[]; metadata={}
    for panel,(models,metals) in PANELS.items():
        f=m[m.model_id.isin(models)&m.metal.isin(metals)]
        ids=set.intersection(*[set(f[(f.model_id==model)&(f.state==state)].site_id) for model in models for state in STATES])
        original=len(ids); ids &= set(c.loc[c.status.eq('ok'),'site_id'])
        struct=c[c.site_id.isin(ids)].set_index('site_id')
        metadata[panel]={'performance_panel_n':original,'structure_panel_n':len(ids),'metals':metals,'models':models,'quartile_edges':{}}
        for state in ['apo','afdb']:
            col='all_atom_rmsd_apo_holo_A' if state=='apo' else 'all_atom_rmsd_afdb_holo_A'
            values=struct[col].astype(float)
            edges=np.unique(values.quantile([0,.25,.5,.75,1]).to_numpy())
            metadata[panel]['quartile_edges'][state]=edges.tolist()
            bins=pd.cut(values,edges,include_lowest=True,labels=False)
            for model in models:
                h=f[(f.model_id==model)&(f.state=='holo')&f.site_id.isin(ids)].set_index('site_id')
                t=f[(f.model_id==model)&(f.state==state)&f.site_id.isin(ids)].set_index('site_id')
                z=struct[['af_state_class']].copy();z['rmsd']=values;z['quartile']=bins
                z['holo']=h.site_retrieved_primary_at_5.astype(int)
                z['retained']=t.site_retrieved_primary_at_5.astype(int)
                z['delta']=z.retained-z.holo
                z['unit']=q.nr30_cluster_id.reindex(z.index)
                z['unit']=z.unit.where(z.unit.notna()&z.unit.ne(''),q.site_family_id.reindex(z.index))
                assert z[['rmsd','holo','retained','unit']].notna().all().all()
                est,lo,hi=ci(z,'delta',panel+model+state+'delta')
                pairs.append(dict(panel=panel,model=model,state=state,n=len(z),holo_recall=z.holo.mean(),target_recall=z.retained.mean(),delta=est,ci_low=lo,ci_high=hi))
                for b in sorted(z.quartile.unique()):
                    selected=z[z.quartile.eq(b)&z.holo.eq(1)]
                    curves.append(row(selected,panel+model+state+str(b),panel=panel,model=model,state=state,quartile=int(b)+1,n_group=int(z.quartile.eq(b).sum()),lower=edges[int(b)],upper=edges[int(b)+1]))
                if state=='afdb':
                    for cat,g in z.groupby('af_state_class'):
                        r=row(g[g.holo.eq(1)],panel+model+cat,panel=panel,model=model,state=state,category=cat,n_group=len(g),top5_recall=float(g.retained.mean()),holo_recall=float(g.holo.mean()))
                        categories.append(r)
                print('DONE',panel,model,state,'n=',len(z),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    tables={'rmsd_retention.csv':pd.DataFrame(curves),'e3_category_performance.csv':pd.DataFrame(categories),'paired_top5_effects.csv':pd.DataFrame(pairs)}
    for name,table in tables.items(): table.to_csv(OUT/name,index=False)
    manifest={'version':'top5_gap_association_v1','bootstraps':B,'bootstrap_unit':'nr30_cluster_id, fallback site_family_id','panels':metadata,'inputs':{str(x.relative_to(P)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [mp,cp,qp]},'artifacts':{name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in tables},'interpretation':'observational association; quartiles fixed without model outcomes; retention conditional on holo Top5 success'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(pairs).to_string(index=False));print('COMPLETE',OUT,flush=True)

if __name__=='__main__': main()

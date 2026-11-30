"""Paper summaries for the completed current-endpoint StateBridge experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'data/analysis/v3_donor_hull_3A/statebridge_adapter'
FULL=ROOT/'full'
OUT=PROJECT/'data/analysis/v3_donor_hull_3A/paper_refresh_20260911/statebridge'
STATES=('holo','apo','afdb')
METHODS=('loose_native','holo_only_small','multistate_small','gap_aware_small')
LABELS={'loose_native':'Native (same pool)','holo_only_small':'Holo-only',
        'multistate_small':'Multistate','gap_aware_small':'StateBridge','pool_upper_bound':'Full-pool ceiling'}

def ci(values,units,key):
    values=np.asarray(values,dtype=float)
    f=pd.DataFrame({'unit':units,'x':values}).groupby('unit').x.agg(['sum','size'])
    rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
    idx=rng.integers(0,len(f),size=(2000,len(f)))
    estimates=f['sum'].to_numpy()[idx].sum(1)/f['size'].to_numpy()[idx].sum(1)
    lo,hi=np.quantile(estimates,[.025,.975])
    return dict(estimate=float(values.mean()),ci_low=float(lo),ci_high=float(hi),n=len(values),n_groups=len(f))

def main():
    assert json.loads((FULL/'progress.json').read_text())['stage']=='complete'
    OUT.mkdir(parents=True,exist_ok=True)
    m=pd.read_parquet(FULL/'site_metrics.parquet')
    q=pd.read_csv(FULL/'cohort_nr30.csv',keep_default_na=False)
    c=pd.read_csv(ROOT/'outer_components.csv',keep_default_na=False)
    unit={cl:r.component_id for r in c.itertuples() for cl in json.loads(r.clusters_json)}
    site_units=q.set_index('site_id').nr30_cluster_id.map(unit)
    assert len(q)==303 and site_units.notna().all()
    m['unit']=m.site_id.map(site_units)
    assert m.unit.notna().all()
    assert not m.duplicated(['model_id','method','budget','site_id','state']).any()
    assert m.groupby(['model_id','method','budget','state']).site_id.nunique().eq(303).all()
    selection=pd.read_csv(FULL/'epoch_selection.csv')
    assert len(selection)==90
    assert not selection.duplicated(['model_id','outer_fold','method','seed']).any()
    rows=[];effects=[];retention=[]
    for (model,method,budget,state),g in m.groupby(['model_id','method','budget','state']):
        rows.append(dict(model=model,method=method,budget=budget,state=state,**ci(g.hit,g.unit,model+method+budget+state)))
    top=m[m.budget.astype(str).eq('5')]
    for model,g in top.groupby('model_id'):
        p=g.pivot(index='site_id',columns=['method','state'],values='hit').astype(float)
        units=site_units.loc[p.index]
        for newer,base in [('gap_aware_small','loose_native'),('multistate_small','holo_only_small'),
                           ('gap_aware_small','multistate_small'),('holo_only_small','loose_native')]:
            for state in STATES:
                effects.append(dict(model=model,contrast=newer+'-'+base,quantity='recall_change',state=state,
                                    **ci(p[newer,state]-p[base,state],units,model+newer+base+state)))
            for state in ('apo','afdb'):
                v=(p[base,'holo']-p[base,state])-(p[newer,'holo']-p[newer,state])
                effects.append(dict(model=model,contrast=newer+'-'+base,quantity='gap_reduction',state=state,
                                    **ci(v,units,model+newer+base+state+'gap')))
        for method in METHODS:
            for state in ('apo','afdb'):
                good=p[method,'holo'].eq(1)
                retention.append(dict(model=model,method=method,state=state,
                                      **ci(p.loc[good,(method,state)],units[good],model+method+state+'retention')))
    summary=pd.DataFrame(rows);effect=pd.DataFrame(effects)
    summary.to_csv(OUT/'performance.csv',index=False)
    effect.to_csv(OUT/'paired_effects.csv',index=False)
    pd.DataFrame(retention).to_csv(OUT/'retention.csv',index=False)
    selection.groupby(['model_id','method']).best_epoch.agg(['min','median','max']).to_csv(OUT/'selected_epochs.csv')
    fold=q.merge(pd.read_csv(ROOT/'outer_folds.csv',keep_default_na=False),on='nr30_cluster_id')
    fold.groupby('outer_fold').agg(sites=('site_id','nunique'),clusters=('nr30_cluster_id','nunique')).to_csv(OUT/'fold_counts.csv')
    lines=[r'\begin{table}[!htb]',r'\centering',
           r'\caption{StateBridge on the shared 303-site zinc panel. Values are Top-5 recall (\%) from five-fold out-of-fold predictions, with scores averaged over three seeds. Native ordering and learned variants use exactly the same expanded candidate pool. The full-pool ceiling uses all candidates and is not a Top-5 result.}',
           r'\label{tab:statebridge}',r'\begin{tabular}{lrrr}',r'\toprule',r'Method & Holo & Apo & AlphaFold\\',r'\midrule']
    for j,model in enumerate(('AllMetal3D','SuperMetal')):
        if j: lines.append(r'\midrule')
        lines.append(r'\multicolumn{4}{l}{\textit{'+model+r'}}\\')
        for method in (*METHODS,'pool_upper_bound'):
            budget='all' if method=='pool_upper_bound' else '5'
            a=summary[(summary.model==model)&(summary.method==method)&(summary.budget.astype(str)==budget)].set_index('state')
            values=[100*a.loc[s,'estimate'] for s in STATES]
            label=LABELS[method]
            lines.append(label+' & '+' & '.join(f'{v:.2f}' for v in values)+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (OUT/'statebridge_table.tex').write_text('\n'.join(lines)+'\n')
    manifest={'n_sites':303,'n_components':int(site_units.nunique()),'jobs':90,'models':sorted(m.model_id.unique()),
              'uncertainty':'2000 paired component bootstrap resamples, conditional on three-seed ensemble',
              'source_sha256':hashlib.sha256((FULL/'site_metrics.parquet').read_bytes()).hexdigest(),
              'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(summary[(summary.budget.astype(str)=='5')|(summary.method=='pool_upper_bound')].to_string(index=False))
    print(effect.to_string(index=False))

if __name__=='__main__':main()

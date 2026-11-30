#!/usr/bin/env python3
"""Re-evaluate/retrain the published StateBridge design on the uniform 3-A gold.

The frozen adapter supplies features, network, losses and training procedure.
This entry point changes only the cohort, labels and one-to-one validation metric.
Original assets and experiments are read-only.
"""
from __future__ import annotations
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import evaluation as ev
import statebridge_adapter_v2 as sb
from site_definition_revision import hull_distance

ROOT = ev.PROJECT / 'data/analysis/v3_donor_hull_3A/statebridge_adapter'
FULL = ROOT / 'full'
OLD = sb.FULL
RAW_MANIFEST = sb.V1.read_model_manifest
RAW_TABLES = sb.V1.read_zn_tables
METHODS = ('holo_only_small', 'multistate_small', 'gap_aware_small')

def tables():
    return (pd.read_csv(FULL/'cohort_qc.csv', keep_default_na=False),
            pd.read_csv(FULL/'cohort_nr30.csv', keep_default_na=False))

def manifest(model):
    qc, _ = tables()
    return RAW_MANIFEST(model).query('site_id in @qc.site_id').copy()

def progress(stage, **kw):
    sb.atomic_json(FULL/'progress.json', dict(stage=stage, time=sb.utcnow(), **kw))

def configure():
    sb.ROOT, sb.FULL, sb.JOBS = ROOT, FULL, FULL/'jobs'
    sb.VERSION = 'statebridge_uniform3A_hull3A_20260911'
    sb.METHODS = {k: sb.METHODS[k] for k in METHODS}
    sb.read_tables = tables
    sb.V1.read_model_manifest = manifest
    sb.site_recall = site_recall

def score_chunk(task):
    frame, vertices = task
    frame = frame.copy()
    frame['hull_distance_A'] = [hull_distance(p, vertices) for p in
        frame[['coordinate_x','coordinate_y','coordinate_z']].to_numpy(float)]
    return frame

def outcomes(pool, pairs, inputs, sites, scores, budget=5, tolerance=3.0):
    """Maximum-cardinality, minimum-distance matching, as in the evaluator."""
    p = pool.copy()
    p['score'] = scores
    p = p.sort_values(['input_id','state','score','native_prior','candidate_id'],
                     ascending=[True,True,False,False,True])
    p['rank'] = p.groupby(['input_id','state']).cumcount()+1
    ranks = p.set_index('candidate_id')['rank'].to_dict()
    positive = pairs.loc[pairs.site_id.isin(sites) & pairs.hull_distance_A.le(tolerance+1e-8)].copy()
    positive['rank'] = positive.prediction_id.map(ranks)
    if budget is not None:
        positive = positive.loc[positive['rank'].le(budget)]
    groups = {k: g for k,g in positive.groupby(['input_id','state'])}
    rows = []
    relevant = inputs.loc[inputs.site_id.isin(sites)].drop_duplicates(['site_id','state'])
    for key, group in relevant.groupby(['input_id','state']):
        hits = set()
        edges = groups.get(key)
        if edges is not None and len(edges):
            ids = sorted(group.site_id.unique()); predictions = sorted(edges.prediction_id.unique())
            si = {s:i for i,s in enumerate(ids)}; pi = {p:i for i,p in enumerate(predictions)}
            cost = np.full((len(ids),len(predictions)+len(ids)),1e9)
            cost[:,len(predictions):] = 0
            for row in edges.itertuples():
                cost[si[row.site_id],pi[row.prediction_id]] = -1e6+row.hull_distance_A+row.rank*1e-5+pi[row.prediction_id]*1e-8
            rr, cc = linear_sum_assignment(cost)
            hits = {ids[r] for r,c in zip(rr,cc) if c<len(predictions) and cost[r,c]<0}
        rows.extend(dict(site_id=r.site_id,state=r.state,input_id=r.input_id,hit=r.site_id in hits)
                    for r in group.itertuples())
    return pd.DataFrame(rows)

def site_recall(pool,pairs,inputs,site_ids,scores,budget=5):
    result = outcomes(pool,pairs,inputs,site_ids,scores,budget)
    return result.groupby('state').hit.mean().to_dict()

def prepare():
    FULL.mkdir(parents=True,exist_ok=True)
    gold = ev.load_gold()
    metric = pd.read_parquet(ev.OUTPUT_DIR/'site_level_metrics.parquet')
    metric = metric[metric.run_id.eq('full_v1')]
    eligible = metric[metric.model_id.isin(sb.MODELS) & metric.evaluation_status.eq('evaluable')]
    complete = eligible.groupby('site_id').apply(lambda x:len(x[['model_id','state']].drop_duplicates()),include_groups=False)
    selected = set(gold.loc[gold.evaluation_identity_selected & gold.metal.eq('ZN'),'site_id']) & set(complete[complete.eq(6)].index)
    all5 = metric[metric.model_id.isin(['AllMetal3D','BioMetAll','BiteNet-I','MOM2','SuperMetal']) & metric.evaluation_status.eq('evaluable') & metric.in_nr30 & metric.metal.eq('ZN')]
    # Some adapters spell the BiteNet name differently: require all observed five models.
    panel_models = sorted(metric.model_id.unique())
    all5 = metric[metric.model_id.isin(panel_models) & metric.evaluation_status.eq('evaluable') & metric.in_nr30 & metric.metal.eq('ZN')]
    counts = all5.groupby('site_id').apply(lambda x:len(x[['model_id','state']].drop_duplicates()),include_groups=False)
    common = set(counts[counts.eq(15)].index)
    qc, _ = RAW_TABLES()
    qc = qc[qc.site_id.isin(selected)].copy()
    lookup = gold.set_index('site_id')
    qc['canonical_donor_signature'] = qc.site_id.map(lookup.canonical_donor_signature)
    qc['site_family_id'] = [sb.stable_hash([u,s])[:20] for u,s in zip(qc.uniprot_accession,qc.canonical_donor_signature)]
    nr = qc[qc.site_id.isin(common)].copy()
    assert len(nr)==303, f'Unexpected common Zn cohort: {len(nr)}'
    sb.atomic_csv(FULL/'cohort_qc.csv',qc); sb.atomic_csv(FULL/'cohort_nr30.csv',nr)
    comp, folds = sb.component_folds()
    sb.atomic_csv(ROOT/'outer_components.csv',comp); sb.atomic_csv(ROOT/'outer_folds.csv',folds)
    # Same accession must also remain together, in addition to cluster/family/input.
    assigned = qc.merge(folds,on='nr30_cluster_id')
    assert assigned.groupby('uniprot_accession').outer_fold.nunique().max()==1
    design = dict(version=sb.VERSION, methods=list(METHODS), seeds=list(sb.SEEDS),epochs=sb.MAX_EPOCHS,
                  gold=sb.sha256(ev.OUTPUT_DIR/'gold/evaluation_gold.parquet'),
                  hulls=sb.sha256(ev.OUTPUT_DIR/'gold/donor_hulls.parquet'),
                  implementation=sb.sha256(Path(__file__)), frozen_training=sb.sha256(Path(sb.__file__)),
                  qc_sites=len(qc),nr30_sites=len(nr),folds=sb.sha256(ROOT/'outer_folds.csv'),
                  criterion='uniform 3A holo atoms; distance to current-state donor hull <=3A',
                  validation='one-to-one maximum-cardinality matching',candidate_pool='frozen native-score NMS 2A')
    design['design_fingerprint']=sb.stable_hash(design)
    if (ROOT/'design_manifest.json').exists():
        assert json.loads((ROOT/'design_manifest.json').read_text())==design,'Changed design; use a new output directory'
    sb.atomic_json(ROOT/'design_manifest.json',design)
    if (FULL/'candidate_site_pairs.parquet').exists(): return
    progress('labels',qc_sites=len(qc),nr30_sites=len(nr))
    pool = pd.read_parquet(OLD/'candidate_pool_nms.parquet')
    input_fold = {}
    sf = assigned.set_index('site_id').outer_fold.to_dict()
    for model in sb.MODELS:
        man = manifest(model)
        for r in man.itertuples():
            key=(model,'sha256:'+r.input_sha256)
            assert key not in input_fold or input_fold[key]==sf[r.site_id]
            input_fold[key]=sf[r.site_id]
    pool = pool[[ (m,i) in input_fold for m,i in zip(pool.model_id,pool.input_id)]].copy()
    pool['outer_fold']=[input_fold[(m,i)] for m,i in zip(pool.model_id,pool.input_id)]
    oldpairs = pd.read_parquet(OLD/'candidate_site_pairs.parquet')
    pairs = oldpairs[oldpairs.site_id.isin(selected) & oldpairs.candidate_id.isin(pool.candidate_id)].copy()
    hulls = pd.read_parquet(ev.OUTPUT_DIR/'gold/donor_hulls.parquet').set_index(['site_id','state'])
    tasks = [(g,json.loads(hulls.loc[key,'vertices_json'])) for key,g in pairs.groupby(['site_id','state'])]
    chunks=[]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for n,g in enumerate(ex.map(score_chunk,tasks),1):
            chunks.append(g)
            if n%100==0: progress('labels',completed=n,total=len(tasks))
    pairs=pd.concat(chunks,ignore_index=True)
    pairs['neighborhood_success']=pairs.hull_distance_A.le(3+1e-8)
    # Compatibility fields in the frozen training API now select the nearest positive.
    pairs['neighborhood_coverage']=-pairs.hull_distance_A
    pairs['neighborhood_overlap']=0
    pairs['outer_fold']=pairs.site_id.map(sf)
    assert pairs[['candidate_id','site_id','state']].duplicated().sum()==0
    sb.atomic_parquet(FULL/'candidate_pool_nms.parquet',pool)
    sb.atomic_parquet(FULL/'candidate_site_pairs.parquet',pairs)
    progress('prepared',qc_sites=len(qc),nr30_sites=len(nr),candidate_rows=len(pool),pair_rows=len(pairs))

def smoke():
    import torch
    pool,pairs,inputs=sb.model_data('AllMetal3D')
    positive=set(pairs.loc[pairs.neighborhood_success,'site_id'])
    sites=set(sorted(positive)[:2])
    net,_,hist,_=sb.train_for_epochs(torch,pool,pairs,inputs,sites,sb.METHODS['gap_aware_small'],'small',17,1)
    assert np.isfinite(hist[0]['train_total'])
    subset=pairs[pairs.site_id.isin(sites)].copy()
    subset['rank']=subset.native_pool_rank
    for _,g in subset.groupby(['input_id','state']):
        direct=ev.assign_pairs(g,'neighborhood',cutoff_rank=5,require_success=True)
        got=outcomes(pool,g,inputs,sites,pool.native_prior.to_numpy(),5)
        got=set(got.loc[got.input_id.eq(g.input_id.iloc[0]) & got.state.eq(g.state.iloc[0]) & got.hit,'site_id'])
        assert got==set(direct)
    print('SMOKE_OK: real examples, gradients, current evaluator agreement',flush=True)

def train():
    import torch
    torch.set_num_threads(2)
    original=sb.run_job
    def report_job(*args,**kwargs):
        result=original(*args,**kwargs)
        progress('training',completed=len(list(sb.JOBS.glob('*.pt'))),total=90,
                 model=result['model'],fold=result['outer_fold'],method=result['method'])
        return result
    sb.run_job=report_job
    sb.train_oof()
    progress('training_complete',completed=90,total=90)

def evaluate():
    _,qc,nr=sb.fold_maps(); sites=set(nr.site_id)
    oof=pd.read_parquet(FULL/'oof_predictions.parquet')
    rows=[]
    for model in sb.MODELS:
        pool,pairs,inputs=sb.model_data(model)
        for method in ('loose_native',*METHODS,'pool_upper_bound'):
            if method in ('loose_native','pool_upper_bound'): score=pool.native_prior.to_numpy()
            else:
                pred=oof[oof.model_id.eq(model)&oof.run_id.eq(method)].set_index('item_id')
                score=pool.candidate_id.map(pred.native_score).fillna(-1e30).to_numpy()
                required=pool.input_id.isin(sb.ids_for_sites(inputs,sites))
                assert np.all(score[required]>-1e29)
            for budget in (1,3,5,10,None) if method!='pool_upper_bound' else (None,):
                r=outcomes(pool,pairs,inputs,sites,score,budget)
                r['model_id']=model;r['method']=method;r['budget']='all' if budget is None else str(budget)
                rows.append(r)
    metrics=pd.concat(rows,ignore_index=True)
    metrics['nr30_cluster_id']=metrics.site_id.map(nr.set_index('site_id').nr30_cluster_id)
    assert not metrics.duplicated(['model_id','method','budget','site_id','state']).any()
    sb.atomic_parquet(FULL/'site_metrics.parquet',metrics)
    summary=metrics.groupby(['model_id','method','budget','state']).agg(n=('hit','size'),recall=('hit','mean')).reset_index()
    sb.atomic_csv(FULL/'summary.csv',summary)
    progress('complete',nr30_sites=len(nr),models=list(sb.MODELS),methods=list(METHODS))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','train','evaluate','all'])
    args=parser.parse_args();configure()
    stages=('prepare','smoke','train','evaluate') if args.stage=='all' else (args.stage,)
    for stage in stages: globals()[stage]()

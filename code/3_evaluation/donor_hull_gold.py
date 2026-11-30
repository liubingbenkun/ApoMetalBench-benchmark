"""Uniform 3-A holo atom identity and state-adapted 3-A hull gold assets."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import gemmi
from tqdm import tqdm
import evaluation as ev
import structure_state_analysis as sa
import site_definition_revision as sd

VERSION='uniform_3A_donor_hull_v1'
OUT=ev.PROJECT/'data/evaluation/v3_donor_hull_3A'

def derive(row):
    meta=dict(row);meta['legacy_canonical_donor_signature']=row['canonical_donor_signature']
    meta['gold_definition_version']=VERSION
    rows=[]
    try:
        raw=np.array([row['gold_metal_'+c] for c in 'xyz'],float)
        named=sd.named_mmcif(row)
        structure=gemmi.read_structure(str(ev.MMCIF_DIR/(row['pdb_id'].lower()+'.cif')))
        identities=[]
        for pos,res in named.items():
            for atom,xyz in res['atoms'].items():
                nearest=structure.cell.find_nearest_pbc_position(gemmi.Position(*raw),gemmi.Position(*xyz),0)
                distance=float(np.linalg.norm(np.array([nearest.x,nearest.y,nearest.z])-raw))
                if distance<=3.0+1e-8:
                    identities.append((int(pos),atom,res['resname']))
        identities=sorted(set(identities));positions={x[0] for x in identities}
        meta['canonical_donor_signature']=';'.join(map(str,sorted(positions)))
        meta['donor_atom_identities_json']=json.dumps(identities)
        meta['donor_residue_count_3A']=len(positions)
        meta['donor_identity_changed']=positions!=ev.parse_int_set(row['canonical_donor_signature'])
        if len(positions)<2: raise ValueError('fewer_than_two_3A_donor_residues')
        holo=sa.canonical_experimental_atoms(row['holo_input_pdb'],row['pdb_id'],row['metal_chain'],row['uniprot_accession'],reference_point=raw)
        gold,shift=ev._adjust_gold_to_site_image(row['pdb_id'],raw,sd.residue_arrays(holo),positions)
        meta.update({'gold_evaluation_'+c:float(v) for c,v in zip('xyz',gold)})
        meta['gold_periodic_image_shift_A']=shift
        states={'holo':sa.canonical_experimental_atoms(row['holo_input_pdb'],row['pdb_id'],row['metal_chain'],row['uniprot_accession'],reference_point=gold),
                'apo':sa.canonical_experimental_atoms(row['apo_input_pdb'],row['selected_apo_pdb_id'],row['selected_apo_chain'],row['uniprot_accession']),
                'afdb':sa.canonical_afdb_atoms(row['afdb_input_pdb'])}
        meta['gold_status']='ok';meta['gold_error']=''
        for state,atoms in states.items():
            rec={'site_id':row['site_id'],'state':state,'gold_definition_version':VERSION,'canonical_donor_signature':meta['canonical_donor_signature'],'donor_atom_identities_json':json.dumps(identities)}
            try:
                v=sd.vertices_for(atoms,identities)
                rec.update(status='ok',error='',vertices_json=json.dumps(v.tolist()))
                if state=='holo':rec['holo_self_hull_distance_A']=sd.hull_distance(gold,v)
            except Exception as exc:rec.update(status='excluded',error=str(exc),vertices_json='[]')
            rows.append(rec)
    except Exception as exc:
        meta['gold_status']='excluded';meta['gold_error']=str(exc)
        for state in ['holo','apo','afdb']:
            rows.append({'site_id':row['site_id'],'state':state,'gold_definition_version':VERSION,'status':'excluded','error':str(exc),'vertices_json':'[]'})
    return meta,rows

def main(args):
    out=OUT/('smoke' if args.smoke else 'gold')
    out.mkdir(parents=True,exist_ok=True)
    fingerprint=ev.stable_hash({'version':VERSION,'source':ev.sha256(ev.QC_PATH),'code':ev.sha256(Path(__file__)),'scope':'smoke' if args.smoke else 'full'})
    manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()).get('fingerprint')==fingerprint:
            print('CACHE_REUSED',out);return
        raise RuntimeError('existing gold version differs; do not overwrite')
    gold=ev.load_dataset_gold().sort_values(['metal','site_id'])
    if args.smoke:gold=gold.groupby('metal').head(1)
    metas=[];regions=[];start=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(m,r) in enumerate(tqdm(pool.map(derive,gold.to_dict('records')),total=len(gold)),1):
            metas.append(m);regions.extend(r)
            if i%25==0 or i==len(gold):ev.atomic_json(out/'progress.json',{'status':'running','completed':i,'total':len(gold),'elapsed_seconds':time.time()-start})
    meta=pd.DataFrame(metas);region=pd.DataFrame(regions)
    assert meta.site_id.is_unique and len(region)==3*len(meta)
    assert not region.duplicated(['site_id','state']).any()
    ev.atomic_parquet(out/'evaluation_gold.parquet',meta)
    ev.atomic_parquet(out/'donor_hulls.parquet',region)
    eligible=meta[meta.gold_status=='ok']
    duplicate=eligible.groupby(['uniprot_accession','metal','canonical_donor_signature']).size()
    stats={'fingerprint':fingerprint,'version':VERSION,'source_sites':len(meta),'identity_eligible':len(eligible),'identity_changed_sites':int(meta.get('donor_identity_changed',pd.Series(dtype=bool)).fillna(False).sum()),'new_signature_duplicate_groups':int((duplicate>1).sum()),'states':region.groupby(['state','status']).size().to_dict(),'gold_errors':meta[meta.gold_status!='ok'].gold_error.value_counts().to_dict(),'status':'complete','scope':'smoke' if args.smoke else 'full','identity_cutoff_A':3.0,'hull_tolerance_A':3.0,'identity_source':'all nonhydrogen target-chain atoms with unique SIFTS identity, nearest periodic image within 3 A of experimental holo metal','legacy_site_id_retained':True,'elapsed_seconds':time.time()-start}
    stats['states']={'|'.join(k):int(v) for k,v in stats['states'].items()}
    ev.atomic_json(manifest,stats);ev.atomic_json(out/'progress.json',{'status':'complete','completed':len(meta),'total':len(meta)})
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=8);main(p.parse_args())

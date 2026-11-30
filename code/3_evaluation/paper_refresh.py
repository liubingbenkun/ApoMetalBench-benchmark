"""Frozen-input manuscript tables and figures for the current donor-hull endpoint."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evaluation as ev
from gap_association import PANELS,STATES,ci

OUT=ev.PROJECT/'data/analysis/v3_donor_hull_3A/paper_refresh_20260911'
FIG=OUT/'figures'
TAU=1.166290649
COLORS={'AllMetal3D':'#4579A6','BioMetAll':'#B5814A','BiteNet-I':'#538C83','MOM2':'#8B75A5','SuperMetal':'#BC6979'}
CLASSES={'near_common_reference':('Near shared reference','#AABDCB'),
         'deviates_from_common_reference':('Away from shared reference','#8873A5'),
         'holo_like':('Holo-like','#4B7DA7'),'apo_like':('Apo-like','#C68B53'),
         'neither':('Neither','#B86572')}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})

def save(fig,name):
    for ext in ('pdf','svg','png'):fig.savefig(FIG/f'{name}.{ext}',dpi=400,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def tables():
    m=pd.read_parquet(ev.OUTPUT_DIR/'site_level_metrics.parquet')
    assert not m.duplicated(['model_id','site_id','state']).any()
    m=m[m.in_nr30 & m.evaluation_status.eq('evaluable')]
    q=pd.read_csv(ev.QC_PATH,keep_default_na=False).set_index('site_id')
    rows=[];effects=[];by_metal=[];paneldata=[]
    for name,(models,metals) in PANELS.items():
        f=m[m.model_id.isin(models)&m.metal.isin(metals)]
        ids=set.intersection(*[set(f[f.model_id.eq(model)&f.state.eq(state)].site_id) for model in models for state in STATES])
        f=f[f.site_id.isin(ids)].copy();f['panel']=name
        f['unit']=f.site_id.map(q.nr30_cluster_id).astype(str);paneldata.append(f)
        for model in models:
            for state in STATES:
                g=f[f.model_id.eq(model)&f.state.eq(state)]
                for k in (1,3,5,10):
                    hit=g[f'site_retrieved_primary_at_{k}'].astype(int)
                    n=int(g.drop_duplicates('input_id').candidate_count.clip(upper=k).sum())
                    z=g.assign(value=hit);r,lo,hi=ci(z,'value',name+model+state+str(k))
                    rows.append(dict(panel=name,model=model,state=state,k=k,n_sites=len(g),n_inputs=g.input_id.nunique(),candidates=n,
                                     precision=hit.sum()/n if n else np.nan,recall=r,ci_low=lo,ci_high=hi))
                for metal,h in g.groupby('metal'):
                    by_metal.append(dict(panel=name,model=model,state=state,metal=metal,n_sites=len(h),recall=h.site_retrieved_primary_at_5.mean()))
            h=f[f.model_id.eq(model)&f.state.eq('holo')].set_index('site_id')
            for state in ('apo','afdb'):
                t=f[f.model_id.eq(model)&f.state.eq(state)].set_index('site_id')
                z=h[['unit']].copy();z['delta']=t.site_retrieved_primary_at_5.astype(int)-h.site_retrieved_primary_at_5.astype(int)
                est,lo,hi=ci(z,'delta',name+model+state+'primary')
                effects.append(dict(panel=name,model=model,state=state,n=len(z),delta=est,ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(OUT/'performance.csv',index=False)
    pd.DataFrame(effects).to_csv(OUT/'paired_effects.csv',index=False)
    pd.DataFrame(by_metal).to_csv(OUT/'metal_performance.csv',index=False)
    pd.concat(paneldata).to_parquet(OUT/'panel_site_metrics.parquet',index=False)
    gold=ev.load_gold();gold=gold[gold.evaluation_identity_selected].copy()
    gold['nr30_cluster_id']=gold.site_id.map(q.nr30_cluster_id)
    stats={'sites':len(gold),'metals':gold.metal.nunique(),'nr30_sites':int(gold.in_nr30.sum()),
           'nr30_metals':gold[gold.in_nr30].metal.nunique(),'nr30_clusters':gold[gold.in_nr30].nr30_cluster_id.nunique(),
           'qc_tiers':gold.qc_tier.value_counts().to_dict()}
    gold.groupby(['metal','in_nr30']).size().rename('n').reset_index().to_csv(OUT/'dataset_composition.csv',index=False)
    (OUT/'dataset_statistics.json').write_text(json.dumps(stats,indent=2))

def landscape():
    path=ev.PROJECT/'data/analysis/v1/e3_reference_separation_v1/full/state_classification.parquet'
    d=pd.read_parquet(path);d=d[d.in_nr30].copy()
    d[['site_id','af_state_class','all_atom_rmsd_apo_holo_A','af_nearest_experimental_A']].to_csv(OUT/'figure3_source.csv',index=False)
    fig,ax=plt.subplots(figsize=(3.45,2.7),layout='constrained')
    for cat,(label,color) in CLASSES.items():
        g=d[d.af_state_class.eq(cat)]
        ax.scatter(g.all_atom_rmsd_apo_holo_A,g.af_nearest_experimental_A,s=7,c=color,alpha=.5,linewidths=0,rasterized=True,label=label)
    ax.axvline(TAU,color='.35',lw=.7,ls='--');ax.plot([.045,TAU],[TAU,TAU],color='.35',lw=.7,ls='--')
    ax.plot([TAU,25],[TAU,25],color='.35',lw=.7,ls='--')
    ax.set(xscale='log',yscale='log',xlim=(.045,25),ylim=(.07,25),xlabel='Apo–holo local RMSD (Å)',ylabel='AF–nearest reference RMSD (Å)')
    ax.text(.03,.96,f'n = {len(d):,} sites',transform=ax.transAxes,va='top',fontsize=7)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,fontsize=6,markerscale=1.6,handletextpad=.2,columnspacing=.8)
    save(fig,'figure3_structure_landscape')
    fig,ax=plt.subplots(figsize=(3.45,1.75),layout='constrained')
    groups=[('Similar experimental structures',['near_common_reference','deviates_from_common_reference']),
            ('Distinct experimental structures',['holo_like','apo_like','neither'])]
    for y,(label,cats) in enumerate(groups):
        total=d.af_state_class.isin(cats).sum();left=0
        for cat in cats:
            n=d.af_state_class.eq(cat).sum();w=n/total*100
            ax.barh(y,w,left=left,color=CLASSES[cat][1],height=.34,edgecolor='white',linewidth=.7)
            if w>=8:ax.text(left+w/2,y,f'{w:.1f}%',ha='center',va='center',fontsize=7,color='white' if cat!='near_common_reference' else '#263746')
            else:ax.annotate(f'{w:.1f}%',(left+w/2,y),xytext=(left+w/2,y+.28),ha='center',fontsize=6.5,arrowprops={'arrowstyle':'-','lw':.5})
            left+=w
        ax.text(0,y-.26,f'{label} (n = {total:,})',fontsize=7,va='center')
    ax.set(xlim=(0,100),ylim=(1.5,-.55),xlabel='Sites within each experimental-reference group (%)',yticks=[])
    ax.spines['left'].set_visible(False)
    save(fig,'figure3_state_composition')
    rows=[]
    for tau in (.8257386874,TAU,1.890587):
        x=d.all_atom_rmsd_apo_holo_A;f=d.all_atom_rmsd_afdb_holo_A;a=d.all_atom_rmsd_afdb_apo_A
        cls=np.where(x<=tau,np.where(np.minimum(f,a)<=tau,'near_common_reference','deviates_from_common_reference'),
                     np.where(np.minimum(f,a)>x,'neither',np.where(f<a,'holo_like','apo_like')))
        for c in CLASSES:rows.append(dict(tau=tau,category=c,n=int((cls==c).sum()),fraction=float((cls==c).mean())))
    pd.DataFrame(rows).to_csv(OUT/'reference_threshold_sensitivity.csv',index=False)

def retention():
    d=pd.read_csv(ev.PROJECT/'data/analysis/v3_donor_hull_3A/gap_association/rmsd_retention.csv',keep_default_na=False)
    sites=pd.read_parquet(OUT/'panel_site_metrics.parquet')
    structure=pd.read_parquet(ev.PROJECT/'data/analysis/v1/e3_reference_separation_v1/full/state_classification.parquet').set_index('site_id')
    for panel in ('multimetal','zinc'):
        for state in ('apo','afdb'):
            fig,ax=plt.subplots(figsize=(3.45,2.35),layout='constrained')
            ids=set(sites[sites.panel.eq(panel)].site_id)&set(structure.index)
            col='all_atom_rmsd_apo_holo_A' if state=='apo' else 'all_atom_rmsd_afdb_holo_A'
            vals=structure.loc[sorted(ids),col]
            edges=vals.quantile([0,.25,.5,.75,1]).to_numpy()
            median=vals.groupby(pd.cut(vals,edges,include_lowest=True,labels=False)).median().to_numpy()
            for j,model in enumerate(PANELS[panel][0]):
                g=d[d.panel.eq(panel)&d.state.eq(state)&d.model.eq(model)].sort_values('quartile')
                y=g.retention.to_numpy()*100
                ax.errorbar(median,y,yerr=np.vstack([y-g.ci_low*100,g.ci_high*100-y]),color=COLORS[model],marker=['o','s','^','D','v'][j],ms=3.5,lw=1.1,elinewidth=.7,capsize=2,label=model)
            ax.set(ylim=(0,100),xlabel=f'{"Apo" if state=="apo" else "AF"}–holo local RMSD (Å)',ylabel='Top-5 recall retention (%)')
            ax.set_title('Experimental apo' if state=='apo' else 'AlphaFold',loc='left',fontsize=9,pad=5)
            ax.grid(axis='y',color='.92',lw=.5);ax.set_axisbelow(True)
            ax.legend(fontsize=6.5,loc='lower left',ncol=1)
            save(fig,f'figure4_{panel}_{state}_retention')

def metal_effects():
    d=pd.read_csv(OUT/'metal_performance.csv',keep_default_na=False)
    d=d[d.panel.eq('multimetal')]
    metals=['MG','CA','ZN','MN','CO','FE','CU','NA','K','NI']
    for state in ('apo','afdb'):
        h=d[d.state.eq('holo')].set_index(['model','metal']);t=d[d.state.eq(state)].set_index(['model','metal'])
        delta=(t.recall-h.recall).unstack('metal').reindex(index=PANELS['multimetal'][0],columns=metals)*100
        fig,ax=plt.subplots(figsize=(6.9,1.8),layout='constrained')
        im=ax.imshow(delta,vmin=-50,vmax=50,cmap='RdBu',aspect='auto')
        ax.set_xticks(range(len(metals)),[f'{m}\nn={int(h.loc[(PANELS["multimetal"][0][0],m),"n_sites"])}' for m in metals],fontsize=7)
        ax.set_yticks(range(3),PANELS['multimetal'][0]);ax.tick_params(length=0)
        for i in range(3):
            for j in range(len(metals)):ax.text(j,i,f'{delta.iloc[i,j]:+.1f}',ha='center',va='center',fontsize=7,color='white' if abs(delta.iloc[i,j])>30 else '#222222')
        fig.colorbar(im,ax=ax,shrink=.8,label='Change in Top-5 recall (pp)')
        ax.set_title(('Apo' if state=='apo' else 'AlphaFold')+' minus holo',loc='left',fontsize=9)
        save(fig,f'supp_metal_effects_{state}')

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
    tables();landscape();retention();metal_effects()
    ev.atomic_json(OUT/'manifest.json',{'status':'complete','code_sha256':ev.sha256(Path(__file__)),
      'evaluation_sha256':ev.sha256(ev.OUTPUT_DIR/'site_level_metrics.parquet'),'bootstraps':2000,
      'primary':'site recall at five candidates per unique input','figure3':'absolute RMSD and reference-stratified AF geometry',
      'figure4':'conditional retention among holo Top5 successes; 95% cluster bootstrap',
      'artifacts':{p.name:ev.sha256(p) for p in OUT.glob('*.csv')}})
    print(pd.read_csv(OUT/'paired_effects.csv').to_string(index=False))
    print('PAPER_ANALYSIS_COMPLETE',flush=True)

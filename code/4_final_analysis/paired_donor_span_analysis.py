"""Reproduce the paired comparisons from the cached site outcomes and geometry (NumPy)."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
def indexed(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {r["site_id"]: r for r in rows}
    assert len(data) == len(rows)
    return data
hits = indexed(HERE/"site_outcomes.csv")
sites = sorted(hits)
assert len(sites)==2262
metal = np.array([hits[k]["metal"] for k in sites])
cluster = np.array([hits[k]["nr30_cluster_id"] for k in sites])
hard = np.isin(metal,["MG","CA","MN","NA","K"])
zcc = np.isin(metal,["ZN","CO","CU"])
assert hard.sum()==1796 and zcc.sum()==405 and len(np.unique(cluster))==1242
def field(src, col):
    return np.array([float(src.get(k,{}).get(col) or "nan") for k in sites])
ha, hf, af = [field(hits, "all_atom_rmsd_"+p+"_A") for p in ("apo_holo","afdb_holo","afdb_apo")]
complete = np.isfinite(ha+hf+af)
assert complete.sum()==2210
span = field(hits, "donor_span_af")-field(hits, "donor_span_apo")
def hit(model,state):
    return np.array([int(hits[k][model+"_"+state]=="True") for k in sites])
def shift(model):
    return 100*(hit(model,"afdb")-hit(model,"apo"))
am,bn = shift("AllMetal3D"),shift("BiteNet-I")
assert np.isclose(am[hard].mean(),-6.458797327394209) and np.isclose(bn[hard].mean(),2.6169265033407574)
def summarize(label, mask, y, median=False):
    x=y[mask]
    assert np.isfinite(x).all()
    groups, ix=np.unique(cluster[mask],return_inverse=True)
    rng=np.random.default_rng(20261207)
    pick=rng.integers(0,len(groups),size=(2000,len(groups)))
    if median:
        order=np.argsort(x)
        counts=np.array([np.bincount(row,minlength=len(groups)) for row in pick],dtype=np.int16)
        cumulative=counts[:,ix[order]].cumsum(axis=1)
        n=cumulative[:,-1:]
        boot=np.mean([x[order][(cumulative>k).argmax(axis=1)] for k in [(n-1)//2,n//2]],axis=0)
        point=np.median(x)
    else:
        boot=np.bincount(ix,weights=x)[pick].sum(axis=1)/np.bincount(ix)[pick].sum(axis=1)
        point=x.mean()
    lo,hi=np.percentile(boot,[2.5,97.5])
    return [label,len(x),len(groups),point,lo,hi]

def contrast(name,left,right,y):
    """Bootstrap the difference of two means, preserving clusters shared by the groups."""
    assert not np.any(left&right)
    mask=left|right
    groups,ix=np.unique(cluster[mask],return_inverse=True)
    pick=np.random.default_rng(20261207).integers(0,len(groups),size=(2000,len(groups)))
    def avg(m):
        n=np.bincount(ix,weights=m[mask])[pick].sum(axis=1)
        return np.bincount(ix,weights=(y*m)[mask])[pick].sum(axis=1)/n
    return [name,mask.sum(),len(groups),y[left].mean()-y[right].mean(),*np.percentile(avg(left)-avg(right),[2.5,97.5])]

def main():
    rows=[]
    for name,mask in [("Hard-O",hard),("Zn/Co/Cu",zcc),("Zn/Co/Cu/Fe/Ni",~hard)]:
        for label,delta in [("AllMetal3D",am),("BiteNet-I",bn),("BiteNet-I minus AllMetal3D",bn-am)]:
            rows.append(summarize(name+" "+label,mask,delta))
        for subset,submask in [("complete",complete),("both <=0.45",complete&(ha<=.45)&(hf<=.45))]:
            m=mask&submask&np.isfinite(span)
            rows.append(summarize(name+" "+subset+" AF minus apo span (A)",m,span,True))
    for name,m in [("larger AF span",span>0),("equal or smaller AF span",span<=0)]:
        mask=hard&complete&m
        for label,delta in [("AllMetal3D",am),("BiteNet-I",bn),("BiteNet-I minus AllMetal3D",bn-am)]:
            rows.append(summarize("Hard-O "+name+" "+label,mask,delta))
    for name,m in [("Zn/Co/Cu",zcc),("Zn/Co/Cu/Fe/Ni",~hard)]:
        for label,d in [("AllMetal3D",am),("BiteNet-I",bn),("AllMetal3D minus BiteNet-I",am-bn)]:
            rows.append(contrast(name+" minus Hard-O "+label,m,hard,d))
    for margin in [None,.1,.2]:
        m=hard&complete&np.isfinite(span)
        if margin is not None: m &= abs(ha-hf)<=margin
        for label,d in [("AllMetal3D",am),("BiteNet-I",bn)]:
            a,b=m&(span>0),m&(span<=0)
            rows.append(contrast(f"Span contrast {label} tolerance {margin} ({a.sum()} vs {b.sum()})",a,b,d))
    with (HERE/"paired_estimates.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["contrast","sites","clusters","estimate","lo95","hi95"])
        w.writerows(rows)
    for row in rows: print(*row[:3],*[round(v,4) for v in row[3:]])
if __name__=="__main__":
    main()

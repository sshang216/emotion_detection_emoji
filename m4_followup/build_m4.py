"""M4: real-response KL fit with baseline support preserved and +/-25% per active coefficient."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

def fit_m4(x,y,p0,neutral):
    from real_prototype_study import logq,T,REG
    active=(p0>0)&(y.sum(0)[:,None]>0)
    active[neutral]=False
    ref=p0[active]
    if not len(ref): return p0.copy()
    bounds=list(zip(.75*ref,np.minimum(1,1.25*ref)))
    def obj(flat):
        p=p0.copy();p[active]=flat
        lq=logq(x,p)
        g=-2*np.einsum('ne,nef->ef',np.exp(lq)-y,p[None,:,:]-x[:,None,:])/(len(x)*28*T)
        diff=flat-ref
        return -np.sum(y*lq)/len(x)+REG*np.mean(diff**2),g[active]+2*REG*diff/diff.size
    res=minimize(obj,ref,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10})
    if not res.success: raise RuntimeError(res.message)
    p=p0.copy();p[active]=res.x
    p=p.astype(np.float32).astype(float)
    assert np.array_equal(p[~active],p0[~active])
    assert (p[active]>=.75*ref-1e-7).all() and (p[active]<=1.25*ref+1e-7).all()
    return p

def fit_m4b(p0,p3):
    """At most 25% M3 interpolation and 35% relative L2 displacement."""
    norm=np.linalg.norm(p0,axis=1); diff=p3-p0; shift=np.linalg.norm(diff,axis=1)
    alpha=np.minimum(.25,np.divide(.35*norm,shift,out=np.zeros_like(norm),where=shift>0))
    p=(p0+alpha[:,None]*diff).astype(np.float32).astype(float)
    assert np.all(np.linalg.norm(p-p0,axis=1)<=.35*norm+1e-7)
    return p

def main():
    a=argparse.ArgumentParser();a.add_argument('--package',type=Path,required=True);a.add_argument('--out',type=Path,default=Path('m4_results'));a=a.parse_args()
    pkg=a.package.resolve();sys.path.insert(0,str(pkg))
    from real_prototype_study import read,write,evaluate,summarize,export
    r=pkg/'real_study_results'/(pkg/'real_study_results/LATEST.txt').read_text().strip()
    man=json.loads((r/'manifest.json').read_text());e,f=man['emojis'],man['features'];n=e.index('😐')
    x,y,p0=[np.load(r/(k+'.npy')) for k in ('X_real','P_real','P_initial')]
    keys=[(t['subject_id'],t['image_name']) for t in read(r/'real_distribution.csv')]
    a.out.mkdir(parents=True,exist_ok=True);oof=[]
    for s in sorted(set(k[0] for k in keys),key=int):
        te=np.array([k[0]==s for k in keys]); d=a.out/('heldout_'+s);d.mkdir(exist_ok=True)
        p=fit_m4(x[~te],y[~te],p0,n);np.save(d/'M4.npy',p)
        b=fit_m4b(p0,np.load(r/f'heldout_{s}/M3.npy'));np.save(d/'M4B.npy',b)
        oof+=evaluate({'M4':p,'M4B':b},x[te],y[te],[k for k,b in zip(keys,te) if b],e,s)
    p=fit_m4(x,y,p0,n);np.save(a.out/'M4.npy',p);export(a.out/'prototypes_real_M4.py',p,e,f,'real-only-M4-support-bounded')
    b=fit_m4b(p0,np.load(r/'final_model/M3.npy'));np.save(a.out/'M4B.npy',b);export(a.out/'prototypes_real_M4B.py',b,e,f,'real-only-M4B-vector-bounded')
    write(a.out/'m4_oof_predictions.csv',oof);write(a.out/'m4_oof_summary.csv',summarize(oof,['model']))
    write(a.out/'coefficient_changes.csv',[dict(emoji=v,feature=w,M0=p0[j,k],M4=p[j,k],M4B=b[j,k],delta_M4=p[j,k]-p0[j,k],delta_M4B=b[j,k]-p0[j,k],votes=int(round(y[:,j].sum()*10))) for j,v in enumerate(e) for k,w in enumerate(f)])
    print(summarize(oof,['model']))
if __name__=='__main__':main()

"""Audit supplied recorded feature runs and compare all six on identical EMA input."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
GROUPS={'happy':'😀🤣🤭😆🙂😊😉','sad':'😞😔🙁😢😭','anger':'😤😡😠','surprised':'😮😱😨','suspicion':'🤨😒🫤😏','neutral':'😐'}
MODELS=('M0','M2','M3','M3C','M4','M4B')
def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE/'results');a=p.parse_args()
    s=json.loads((HERE/'compare_six/model_matrices/schema.json').read_text());e=s['emojis'];f=s['features']
    mats={m:np.load(HERE/'compare_six/model_matrices'/f'{m}.npy').astype(np.float32) for m in MODELS}
    frames=[];audit=[];segments=[]
    for path in sorted(a.runs.glob('*/frames.csv')):
        d=pd.read_csv(path);v=d[d.status=='valid'].copy();run=path.parent.name;v['run']=run
        meta=json.loads((path.parent/'manifest.json').read_text())
        assert meta['features']==f and meta['emojis']==e
        audit.append(dict(run=run,total=len(d),valid=len(v),calibrating=(d.status=='calibrating').sum(),no_face=(d.status=='no_face').sum(),duration_s=d.time_s.max()))
        for (seg,lab,status),g in d.groupby(['segment','label','status']):
            segments.append(dict(run=run,segment=seg,label=lab,status=status,frames=len(g),start_s=g.time_s.min(),end_s=g.time_s.max()))
        for m in meta['models']:
            pathm=path.parent/'model_matrices'/f'{m}.npy'
            assert hashlib.sha256(pathm.read_bytes()).hexdigest()==meta['matrices_sha256'][m]
            assert np.array_equal(np.load(pathm).astype(np.float32),mats[m])
        if not len(v):continue
        x=v[['ema_'+w for w in f]].to_numpy(np.float32);assert np.isfinite(x).all()
        for m,mat in mats.items():
            dist=np.sqrt(((x[:,None]-mat)**2).mean(2));order=dist.argsort(1,kind='stable');idx=order[:,0]
            if m in meta['models']:
                assert np.array_equal(idx+1,v[m+'_index'])
                assert np.max(abs(dist-v[[m+f'_d_{i:02d}' for i in range(1,31)]].to_numpy()))<1e-6
            v[m+'_emoji']=np.array(e)[idx];v[m+'_margin']=dist[np.arange(len(v)),order[:,1]]-dist[np.arange(len(v)),idx]
        frames.append(v)
    d=pd.concat(frames,ignore_index=True); metrics=[];freq=[]
    for run,part in [*d.groupby('run'),('POOLED',d)]:
        expressive=part[part.label.isin(set(GROUPS)-{'neutral'})]
        for lab,g in [('EXPRESSIVE',expressive),('ALL',part),*part.groupby('label')]:
            for m in MODELS:
                z=g[m+'_emoji'];counts=z.value_counts()
                if not len(z):continue
                # Each frame is one correlated observation; this is descriptive, not independent samples.
                if lab in GROUPS: hit=z.isin(list(GROUPS[lab])).mean()
                elif lab=='EXPRESSIVE':hit=np.mean([v in GROUPS[l] for v,l in zip(z,g.label)])
                else:hit=np.nan
                metrics.append(dict(run=run,label=lab,model=m,frames=len(g),unique=len(counts),neutral_fraction=(z=='😐').mean(),five_fraction=z.isin(list('😉🤪😤😨😐')).mean(),group_match=hit,open_mouth_count=(z=='😮').sum(),top_emoji=counts.index[0],top_fraction=counts.iloc[0]/len(g),mean_margin=g[m+'_margin'].mean()))
                freq.extend(dict(run=run,label=lab,model=m,emoji=v,frames=int(counts.get(v,0))) for v in e)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('run_audit',audit),('segments',segments),('live_metrics',metrics),('live_frequency',freq)]:
        pd.DataFrame(data).to_csv(a.out/(name+'.csv'),index=False,encoding='utf-8-sig')
    print(pd.DataFrame(metrics).query("run=='POOLED' and label=='EXPRESSIVE'").to_string(index=False))
if __name__=='__main__':main()

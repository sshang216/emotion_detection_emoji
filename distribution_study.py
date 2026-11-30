"""Offline label-distribution pilot. Run from the existing project root."""
from __future__ import annotations
import argparse, csv, json, hashlib, shutil, subprocess, sys, platform
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

GROUPS = ['😀🤣🤭😆🙂😊','😉😏🤪','😠😡😤','😣😖😬','😞😔🙁😢😭','🤨😒🙄🫤','😐😑','🤢','😨😱😮']
# Unicode emoji in this project's list are single code points.
LINKS = { '🤢':'😣😖😒😤', '😐':'😑🙂🙁', '😑':'😐😒😔', '😠':'😡😤😒😣', '😡':'😠😤😖', '😤':'😠😡😣😖' }
NOISE = {'low':(.90,.08,.02),'medium':(.70,.25,.05),'high':(.50,.40,.10)}
TEMPS = [.0005,.001,.0025,.005,.01,.02,.05]
REGS = [.01,.1,1.0]

def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write_csv(p,rows,fields=None):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(rows[0]) if rows else []
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(p)

def jwrite(p,d):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(p)

def jread(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def key(r): return (r['subject_id'],r['image_name'])
def index(rows):
    d={key(r):r for r in rows}
    if len(d)!=len(rows): raise ValueError('중복 subject_id/image_name 존재')
    return d

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git():
    try: return subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: return None

def prepare(a):
    from constants import EMOJIS, FEATURE_NAMES
    from prototypes import P
    e=list(EMOJIS); f=list(FEATURE_NAMES); p0=np.asarray(P,dtype=float)
    if len(e)!=30 or len(set(e))!=30 or len(f)!=28 or p0.shape!=(30,28) or '😐' not in e: raise ValueError('30개 emoji / 28개 feature / P shape 확인')
    if not np.isfinite(p0).all() or np.any((p0<0)|(p0>1)) or np.any(p0[e.index('😐')]!=0): raise ValueError('Prototype 범위 또는 neutral 행 오류')
    labels=read_csv(a.labels); sm=index(read_csv(a.summary)); index(labels)
    rows=[]; xs=[]; subjects={}; errors=[]
    for r in labels:
        k=key(r); target=r.get('target_emoji','').strip(); split=r.get('split','').strip().lower().replace('val','validation') if r.get('split','').strip().lower()=='val' else r.get('split','').strip().lower()
        if target not in e or split not in ('train','validation','test') or k not in sm:
            errors.append((k,target,split)); continue
        if subjects.setdefault(k[0],split)!=split: raise ValueError(f'동일 subject 분할 중복: {k[0]}')
        try:
            x=np.array([float(sm[k]['ft_corrected_'+v]) for v in f])
            if not np.isfinite(x).all() or np.any((x<0)|(x>1)): raise ValueError()
            if sm[k].get('face_detected','1')!='1': raise ValueError()
        except (ValueError,KeyError,TypeError): errors.append((k,'feature invalid',split)); continue
        rows.append(dict(subject_id=k[0],image_name=k[1],split=split,target_emoji=target)); xs.append(x)
    if errors: raise ValueError(f'라벨/feature/split 오류 {len(errors)}개: {errors[:12]}')
    if set(sm)!=set(map(key,rows)): raise ValueError('labels와 summary 이미지 목록이 다릅니다.')
    if set(subjects.values())!={'train','validation','test'}: raise ValueError('세 split 모두 필요')
    run=Path(a.runs)/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'); before=run/'before'; before.mkdir(parents=True)
    for src,name in [(a.labels,'labels.csv'),(a.summary,'summary.csv'),('constants.py','constants.py'),('prototypes.py','prototypes.py'),(__file__,'distribution_study.py')]: shutil.copy2(src,before/name)
    gui=Path(__file__).with_name('survey_gui.py')
    if gui.exists(): shutil.copy2(gui,before/gui.name)
    np.save(run/'X.npy',np.array(xs)); np.save(run/'P_initial.npy',p0)
    write_csv(run/'samples.csv',rows)
    rng=np.random.default_rng(a.seed); v=[]; counts=np.zeros((len(rows),30),int); design=[]
    for i,r in enumerate(rows):
        t=r['target_emoji']; idx=e.index(t); similar=set(LINKS.get(t,''))
        for g in GROUPS:
            if t in g: similar.update(g)
        similar=(similar & set(e))-{t}
        if not similar: raise ValueError(f'유사군 미정의: {t}')
        other=set(e)-similar-{t}; prob=np.zeros(30); main,near,far=NOISE[a.noise]
        prob[idx]=main
        for j,vv in enumerate(e):
            if vv in similar: prob[j]=near/len(similar)
            elif vv in other: prob[j]=far/len(other)
        design.append({**r,**{f'p_{j+1:02d}':prob[j] for j in range(30)}})
        for j,choice in enumerate(rng.choice(30,size=10,p=prob)):
            counts[i,choice]+=1; v.append({'rater_id':f'V{j+1:02d}', 'subject_id':r['subject_id'],'image_name':r['image_name'],'selected_emoji':e[choice]})
    write_csv(run/'virtual_responses.csv',v); write_csv(run/'virtual_design.csv',design)
    np.save(run/'virtual_P.npy',counts/10)
    write_csv(run/'virtual_distribution.csv',[{**r,'n':10,**{f'p_{j+1:02d}':counts[i,j]/10 for j in range(30)}} for i,r in enumerate(rows)])
    assignment=[{'subject_id':r['subject_id'],'image_name':r['image_name']} for r in rows if a.scope=='all' or r['split']==a.scope]
    write_csv(run/'survey_assignment.csv',assignment)
    # Freeze visual palette, if complete. No mixed image/Unicode display.
    assets=Path(a.emoji_dir); complete=all((assets/f'{j+1:02d}.png').is_file() for j in range(30))
    if complete:
        dest=run/'emoji_assets'; dest.mkdir()
        for j in range(30): shutil.copy2(assets/f'{j+1:02d}.png',dest)
    manifest={'seed':a.seed,'noise':a.noise,'virtual_raters':10,'real_planned':3,'scope':a.scope,'emojis':e,'features':f,'git_commit':git(),'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':__import__('scipy').__version__,'palette':'png' if complete else 'unicode','sha256':{p.name:digest(p) for p in before.iterdir()},'status':'prepared','split_counts':{s:sum(r['split']==s for r in rows) for s in ('train','validation','test')}}
    jwrite(run/'manifest.json',manifest); Path(a.runs,'LATEST.txt').write_text(run.name+'\n'); print(f'[prepared] {run}\n{manifest["split_counts"]}; actual assignment: {len(assignment)}')

def logq(x,p,t):
    z=-np.mean((x[:,None,:]-p[None,:,:])**2,axis=2)/t
    return z-logsumexp(z,axis=1,keepdims=True)

def kl_rows(y,lq):
    logy=np.zeros_like(y); np.log(y,out=logy,where=y>0)
    return np.sum(y*(logy-lq),axis=1)

def metrics(y,lq):
    if not len(y): return {'n':0,'kl':None,'top1_tie_aware':None,'top3_tie_aware':None,'support':None}
    order=np.argsort(-lq,axis=1,kind='stable'); mode=y==y.max(axis=1,keepdims=True); ix=np.arange(len(y))
    return {'n':len(y),'kl':float(kl_rows(y,lq).mean()),'top1_tie_aware':float(mode[ix,order[:,0]].mean()),'top3_tie_aware':float(np.take_along_axis(mode,order[:,:3],axis=1).any(1).mean()),'support':float(y[ix,order[:,0]].mean())}

def select_temp(x,y,p): return min(TEMPS,key=lambda t:kl_rows(y,logq(x,p,t)).mean())

def lvq(p0,x,y,xv,yv,neutral,seed):
    # Hard-label LVQ baseline, matching previous update rule and validation selection.
    rng=np.random.default_rng(seed); p=p0.copy(); active=np.unique(y)
    for c in active:
        if c==neutral: continue
        s=x[y==c]; w=len(s)/(len(s)+3); p[c]=(1-w)*p[c]+w*np.median(s,axis=0)
    anchor=p.copy(); best=p.copy(); stale=0; lr=.12
    def score(p):
        d=np.sqrt(np.mean((xv[:,None,:]-p[None,:,:])**2,axis=2)); o=np.argsort(d,axis=1); ix=np.arange(len(yv)); correct=d[ix,yv]; d[ix,yv]=np.inf
        return 100*np.mean(o[:,0]==yv)+10*np.mean((o[:,:3]==yv[:,None]).any(1))+2*np.mean(d.min(1)-correct)
    bs=score(p); history=[]
    for epoch in range(1,301):
        updates=0
        for i in rng.permutation(len(x)):
            c=y[i]; d=np.sqrt(np.mean((p-x[i])**2,axis=1)); dc=d[c]; d[c]=np.inf; w=int(np.argmin(d))
            if d[w]-dc>=.015: continue
            if c!=neutral: p[c]+=lr*(x[i]-p[c])
            if w!=neutral and w in active: p[w]-=lr*.35*(x[i]-p[w])
            np.clip(p,0,1,out=p); updates+=1
        for c in active:
            if c!=neutral: p[c]=.995*p[c]+.005*anchor[c]
        sc=score(p); history.append({'epoch':epoch,'validation_hard_score':sc,'updates':updates,'lr':lr})
        if sc>bs+1e-10: bs=sc; best=p.copy(); stale=0
        else: stale+=1
        if not updates or stale>=40: break
        lr=max(.005,lr*.985)
    return best,history

def optimize(p0,start,x,y,active,t,reg,maxiter):
    # CE and KL differ only by target entropy; analytic gradient of CE.
    m=p0.shape[1]; n=len(x)
    def objective(flat):
        p=p0.copy(); p[active]=flat.reshape(-1,m); lq=logq(x,p,t); q=np.exp(lq); delta=q-y
        diff=p[None,:,:]-x[:,None,:]
        loss=-np.sum(y*lq)/n+reg*np.mean((p[active]-p0[active])**2)
        g=-2*np.einsum('ne,nef->ef',delta,diff)/(n*m*t)
        ga=g[active]+2*reg*(p[active]-p0[active])/(len(active)*m)
        return loss,ga.ravel()
    if not len(active): return p0.copy(),{'success':True,'nit':0,'message':'no active class'}
    result=minimize(objective,start[active].ravel(),jac=True,method='L-BFGS-B',bounds=[(0,1)]*(len(active)*m),options={'maxiter':maxiter,'ftol':1e-9})
    p=p0.copy(); p[active]=result.x.reshape(-1,m)
    if not np.isfinite(p).all(): raise RuntimeError('optimizer nonfinite')
    return p,{'success':bool(result.success),'nit':int(result.nit),'message':str(result.message),'objective':float(result.fun)}

def fit(a):
    run=Path(a.run); man=jread(run/'manifest.json'); out=run/'models'
    if out.exists(): raise FileExistsError('이미 학습 시행이 존재합니다. prepare로 새 시행 생성')
    out.mkdir(); e=man['emojis']; f=man['features']; rows=read_csv(run/'samples.csv'); x=np.load(run/'X.npy'); y=np.load(run/'virtual_P.npy'); p0=np.load(run/'P_initial.npy'); hard=np.array([e.index(r['target_emoji']) for r in rows]); split=np.array([r['split'] for r in rows]); tr=split=='train'; va=split=='validation'; neutral=e.index('😐'); active=np.array([j for j in np.unique(hard[tr]) if j!=neutral],dtype=int)
    p1,hist=lvq(p0,x[tr],hard[tr],x[va],hard[va],neutral,man['seed']); write_csv(out/'lvq_history.csv',hist)
    p2=p0.copy()
    for j in active:
        w=y[tr,j]; p2[j]=(w@x[tr]+3*p0[j])/(w.sum()+3)
    models={'M0':p0,'M1':p1,'M2':p2}; temps={k:select_temp(x[va],y[va],p) for k,p in models.items()}
    search=[]; best=None
    for t in TEMPS:
        for reg in REGS:
            p,info=optimize(p0,p2,x[tr],y[tr],active,t,reg,a.maxiter); score=float(kl_rows(y[va],logq(x[va],p,t)).mean()); search.append({'temperature':t,'regularization':reg,'validation_kl':score,**info})
            if best is None or score<best[0]: best=(score,p,t,reg)
    _,models['M3'],temps['M3'],reg=best; write_csv(out/'kl_search.csv',search)
    compare=[]; preds=[]
    for name,p in models.items():
        np.save(out/f'{name}.npy',p); lq=logq(x,p,temps[name]); q=np.exp(lq)
        for s in ('train','validation','test'):
            mask=split==s; compare.append({'model':name,'split':s,'temperature':temps[name],**metrics(y[mask],lq[mask])})
        for i,r in enumerate(rows):
            preds.append({**r,'model':name,'predicted_emoji':e[int(np.argmax(q[i]))],'kl':float(kl_rows(y[i:i+1],lq[i:i+1])[0]),**{f'q_{j+1:02d}':q[i,j] for j in range(30)}})
    write_csv(out/'virtual_comparison.csv',compare); write_csv(out/'virtual_predictions.csv',preds)
    # Preserve float32 values with round-trip precision; no arbitrary small-value truncation.
    lines=['import numpy as np','from constants import EMOJIS, FEATURE_INDEX, NUM_FEATURES',f'PROTOTYPE_VERSION = {("distribution-"+run.name)!r}', 'PROTOTYPE_SPECS = {']
    for j,emoji in enumerate(e): lines.append(f'    {emoji!r}: '+repr({v:float(np.float32(models['M3'][j,k])) for k,v in enumerate(f) if models['M3'][j,k]!=0})+',')
    lines += ['}', 'P = np.zeros((len(EMOJIS), NUM_FEATURES), dtype=np.float32)', 'for row, emoji in enumerate(EMOJIS):', '    for name, value in PROTOTYPE_SPECS[emoji].items():', '        P[row, FEATURE_INDEX[name]] = value']
    (out/'prototypes_optimized.py').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    jwrite(out/'model_config.json',{'temperature':temps,'M3_regularization':reg,'active_emojis':[e[j] for j in active],'frozen_emojis':[v for j,v in enumerate(e) if j not in active],'maxiter':a.maxiter,'matrices_sha256':{k:digest(out/f'{k}.npy') for k in models}})
    man['status']='fitted'; jwrite(run/'manifest.json',man)
    for r in compare:
        if r['split']=='test': print(r)
    print('[fit complete]',out)

def evaluate(a):
    run=Path(a.run); man=jread(run/'manifest.json'); e=man['emojis']; rows=read_csv(run/'samples.csv'); x=np.load(run/'X.npy'); virtual=np.load(run/'virtual_P.npy'); assignment=set(map(key,read_csv(run/'survey_assignment.csv'))); out=run/'models'; config=jread(out/'model_config.json'); files=sorted((run/'real_responses').glob('*.csv')); ids=set(); votes={k:np.zeros(30,int) for k in assignment}; raw=[]
    for path in files:
        rr=read_csv(path); seen=set(); rid=path.stem
        if rid not in {f'R{i:02d}' for i in range(1, 11)}: raise ValueError('Rnn 파일명만 허용')
        for r in rr:
            k=key(r); v=r['selected_emoji']
            if r['rater_id']!=rid or k not in assignment or k in seen or v not in e: raise ValueError(f'응답 오류 {path}: {r}')
            seen.add(k); votes[k][e.index(v)]+=1; raw.append(r)
        if seen!=assignment: raise ValueError(f'{rid}: 미완료 {len(assignment-seen)}장')
        ids.add(rid)
    if not 2<=len(ids)<=10: raise ValueError('완료된 실제 피험자 2~10명 필요 (권장 3명)')
    sel=np.array([i for i,r in enumerate(rows) if key(r) in assignment]); actual=np.array([votes[key(rows[i])] for i in sel])/len(ids); splits=np.array([rows[i]['split'] for i in sel]); dest=run/'evaluations'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); dest.mkdir(parents=True)
    for path in files: shutil.copy2(path,dest/path.name)
    write_csv(dest/'real_distribution.csv',[{**rows[i],'n':len(ids),**{f'p_{j+1:02d}':actual[k,j] for j in range(30)}} for k,i in enumerate(sel)])
    comp=[]; detail=[]
    for name,t in config['temperature'].items():
        if digest(out/f'{name}.npy')!=config['matrices_sha256'][name]: raise ValueError('학습 행렬 변조/교체됨')
        lq=logq(x[sel],np.load(out/f'{name}.npy'),t); q=np.exp(lq); kl=kl_rows(actual,lq)
        for s in ('train','validation','test'):
            mask=splits==s
            if mask.any(): comp.append({'model':name,'split':s,'source':'real_only','raters':len(ids),**metrics(actual[mask],lq[mask])})
        for k,i in enumerate(sel):
            detail.append({**rows[i],'model':name,'predicted_emoji':e[int(q[k].argmax())],'real_modes':' '.join(e[j] for j in np.flatnonzero(actual[k]==actual[k].max())),'kl_real':kl[k],**{f'p_{j+1:02d}':actual[k,j] for j in range(30)},**{f'q_{j+1:02d}':q[k,j] for j in range(30)}})
    write_csv(dest/'real_comparison.csv',comp); write_csv(dest/'real_predictions.csv',detail)
    # Compare synthetic and actual labels with total variation (finite even with zeros).
    tv=.5*np.abs(actual-virtual[sel]).sum(1); unanimous=(actual.max(1)==1); ties=(actual==actual.max(1,keepdims=True)).sum(1)>1
    jwrite(dest/'agreement.json',{'raters':sorted(ids),'images':len(sel),'mean_virtual_real_total_variation':float(tv.mean()),'unanimous_fraction':float(unanimous.mean()),'modal_tie_fraction':float(ties.mean()),'note':'Actual responses not used for fit or tuning. Pilot only.'})
    print('[real evaluation]',dest); [print(r) for r in comp]

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--labels',default='labels.csv'); a.add_argument('--summary',default='batch_results/summary.csv'); a.add_argument('--runs',default='distribution_runs'); a.add_argument('--emoji-dir',default='assets/emojis'); a.add_argument('--seed',type=int,default=42); a.add_argument('--noise',choices=NOISE,default='medium'); a.add_argument('--scope',choices=['test','all'],default='test'); a.set_defaults(fn=prepare)
    a=sub.add_parser('fit'); a.add_argument('--run',required=True); a.add_argument('--maxiter',type=int,default=150); a.set_defaults(fn=fit)
    a=sub.add_parser('evaluate'); a.add_argument('--run',required=True); a.set_defaults(fn=evaluate)
    a=p.parse_args(); a.fn(a)
if __name__=='__main__': main()

"""One webcam input, one neutral calibration and EMA, multiple prototype models.
Place this directory inside emoji_blendshape_project, or pass --project.
No face images or videos are written; CSV stores numeric expression features.
"""
from __future__ import annotations
import argparse, csv, json, hashlib, math, sys, time, shutil
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
import numpy as np

HERE=Path(__file__).resolve().parent
MODELS=('M0','M2','M3','M3C','M4','M4B')
LABELS={'0':'neutral','1':'happy','2':'sad','3':'anger','4':'surprised','5':'suspicion','6':'transition'}
def read_schema():
    return json.loads((HERE/'model_matrices/schema.json').read_text(encoding='utf-8'))
def load_models(schema):
    result={}
    for name in MODELS:
        p=np.load(HERE/'model_matrices'/f'{name}.npy',allow_pickle=False).astype(np.float32)
        if p.shape!=(30,28) or not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise ValueError(name+' invalid matrix')
        if p[schema['emojis'].index('😐')].any(): raise ValueError(name+' neutral must be zero')
        result[name]=p
    return result
def predict(x, p, emojis):
    d=np.sqrt(np.mean((p-x)**2,axis=1))
    order=np.argsort(d,kind='stable')
    i,j=map(int,order[:2])
    return {'emoji':emojis[i],'index':i+1,'second_emoji':emojis[j],'second_index':j+1,'d1':float(d[i]),'d2':float(d[j]),'margin':float(d[j]-d[i]), **{f'd_{k+1:02d}':float(v) for k,v in enumerate(d)}}
def write_csv(path,rows,fields=None):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        if fields is None:
            if not rows: return
            fields=list(rows[0])
        w=csv.DictWriter(file,fieldnames=fields);w.writeheader();w.writerows(rows)
def summary(path,rows,models=MODELS):
    # Aggregate only valid classified samples; do not treat transition as ground truth.
    groups=defaultdict(list)
    for r in rows:
        if r['status']=='valid':
            groups['ALL'].append(r);groups[r['label']].append(r)
    agg=[];freq=[]
    for label,rr in groups.items():
        if not rr:continue
        for m in models:
            counts=Counter(r[m+'_emoji'] for r in rr)
            pairs=[(a,b) for a,b in zip(rr,rr[1:]) if int(b['frame'])==int(a['frame'])+1 and a['segment']==b['segment']]
            switches=sum(a[m+'_emoji']!=b[m+'_emoji'] for a,b in pairs)
            elapsed=sum(float(b['time_s'])-float(a['time_s']) for a,b in pairs)
            agg.append({'label':label,'model':m,'frames':len(rr),'unique_emojis':len(counts),'neutral_fraction':counts['😐']/len(rr),'most_common':counts.most_common(1)[0][0],'most_common_fraction':counts.most_common(1)[0][1]/len(rr),'mean_margin':sum(float(r[m+'_margin']) for r in rr)/len(rr),'switches':switches,'adjacent_pairs':len(pairs),'switches_per_second':switches/elapsed if elapsed>0 else ''})
            freq.extend({'label':label,'model':m,'emoji':e,'frames':n,'fraction':n/len(rr)} for e,n in counts.most_common())
    write_csv(path/'summary.csv',agg)
    write_csv(path/'emoji_frequency.csv',freq)
def replay(csv_path,output,models,schema):
    output.mkdir(parents=True,exist_ok=False)
    with csv_path.open(encoding='utf-8-sig',newline='') as fh: rows=list(csv.DictReader(fh))
    for r in rows:
        if r['status']!='valid':continue
        x=np.array([float(r['ema_'+f]) for f in schema['features']],dtype=np.float32)
        for name,p in models.items():
            r.update({name+'_'+k:v for k,v in predict(x,p,schema['emojis']).items()})
    write_csv(output/'frames.csv',rows,list(dict.fromkeys(k for r in rows for k in r)))
    summary(output,rows,tuple(models))
def run_live(a,schema,models):
    project=a.project.resolve()
    sys.path.insert(0,str(project))
    import cv2
    import mediapipe as mp
    from constants import EMOJIS, FEATURE_INDEX, NUM_FEATURES
    from feature_extractor import BlendshapeFeatureExtractor, NeutralCalibrator, EMASmoother
    f=schema['features'];e=schema['emojis']
    if list(EMOJIS)!=e or NUM_FEATURES!=28 or any(FEATURE_INDEX.get(v)!=i for i,v in enumerate(f)):raise RuntimeError('constants.py order mismatch')
    task=project/'models/face_landmarker.task'
    if not task.is_file():raise FileNotFoundError(task)
    png=a.emoji_dir or project/'assets/emojis'
    icons=[]
    for i in range(30):
        im=cv2.imread(str(png/f'{i+1:02d}.png'),cv2.IMREAD_UNCHANGED)
        icons.append(None if im is None else cv2.resize(im,(74,74),interpolation=cv2.INTER_AREA))
    def put(im,t,x,y,scale=.6,color=(230,230,230)):cv2.putText(im,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    def icon(im,i,x,y):
        pic=icons[i]
        if pic is None:put(im,f'#{i+1:02}',x,y+35);return
        roi=im[y:y+74,x:x+74]
        if pic.ndim==3 and pic.shape[2]==4:
            alpha=pic[:,:,3:4].astype(np.float32)/255
            roi[:]=(pic[:,:,:3]*alpha+roi*(1-alpha)).astype(np.uint8)
        elif pic.ndim==3:roi[:]=pic[:,:,:3]
        else:roi[:]=cv2.cvtColor(pic,cv2.COLOR_GRAY2BGR)
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task),delegate=mp.tasks.BaseOptions.Delegate.CPU),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1,min_face_detection_confidence=.5,min_face_presence_confidence=.5,min_tracking_confidence=.5,output_face_blendshapes=True)
    detector=mp.tasks.vision.FaceLandmarker.create_from_options(options)
    cap=None; out=None; rows=[]
    try:
        cap=cv2.VideoCapture(a.camera,cv2.CAP_AVFOUNDATION) if sys.platform=='darwin' else cv2.VideoCapture(a.camera)
        if not cap.isOpened():raise RuntimeError('Camera cannot open; try --camera 1 or 2')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        out=a.out/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
        shutil.copytree(HERE/'model_matrices',out/'model_matrices')
        shutil.copy2(__file__,out/'compare_live.py')
        metadata={'models':list(models),'features':f,'emojis':e,'camera':a.camera,'calibration_frames':a.calibration,'ema_alpha':a.alpha,'mirror':a.mirror,'source':'single camera common feature vector; labels are instructed expressions, not inferred emotions','frame_images_saved':False,'numpy':np.__version__,'opencv':cv2.__version__,'mediapipe':mp.__version__,'matrices_sha256':{m:hashlib.sha256((HERE/'model_matrices'/f'{m}.npy').read_bytes()).hexdigest() for m in models},'feature_extractor_sha256':hashlib.sha256((project/'feature_extractor.py').read_bytes()).hexdigest(),'landmarker_sha256':hashlib.sha256(task.read_bytes()).hexdigest()}
        (out/'manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        extractor=BlendshapeFeatureExtractor(); calibrator=NeutralCalibrator(a.calibration,28); smoother=EMASmoother(a.alpha,28)
        corrected=np.empty(28,np.float32); label='neutral'; segment=0; frame_id=0; ts=-1; start=time.monotonic(); base_saved=False; had_face=False
        fields=['frame','time_s','timestamp_ms','segment','label','status','calibration_progress']+[prefix+v for prefix in ('raw_','corrected_','ema_') for v in f]
        fields += [m+'_'+k for m in models for k in predict(np.zeros(28,np.float32),models[m],e)]
        print('0 Neutral | 1 Happy | 2 Sad | 3 Anger | 4 Surprise | 5 Suspicion | 6 Transition | r Recalibrate | q Quit')
        print('Saving to',out)
        with (out/'frames.csv').open('w',encoding='utf-8-sig',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=fields);w.writeheader();last_flush=time.monotonic()
            while True:
                ok,frame=cap.read()
                if not ok:break
                if a.mirror:frame=cv2.flip(frame,1)
                elapsed=time.monotonic()-start; ts=max(ts+1,int(elapsed*1000))
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ts)
                row={'frame':frame_id,'time_s':round(elapsed,6),'timestamp_ms':ts,'segment':segment,'label':label,'status':'no_face','calibration_progress':calibrator.progress}
                pred={}
                if result.face_blendshapes:
                    raw=extractor.transform(result.face_blendshapes[0])
                    row.update({'raw_'+v:float(raw[i]) for i,v in enumerate(f)})
                    if not calibrator.ready:
                        calibrator.add(raw);row['status']='calibrating'
                        if calibrator.ready and not base_saved:
                            np.save(out/f'neutral_baseline_segment_{segment}.npy',calibrator._baseline.copy());base_saved=True
                    else:
                        if not had_face:smoother=EMASmoother(a.alpha,28)
                        c=calibrator.apply(raw,corrected);x=smoother.update(c)
                        row.update({'corrected_'+v:float(c[i]) for i,v in enumerate(f)})
                        row.update({'ema_'+v:float(x[i]) for i,v in enumerate(f)})
                        row['status']='valid'
                        for m,p in models.items():
                            pred[m]=predict(x,p,e);row.update({m+'_'+k:v for k,v in pred[m].items()})
                    had_face=True
                else:had_face=False
                row['calibration_progress']=calibrator.progress;w.writerow(row);rows.append(row)
                if time.monotonic()-last_flush>=1:fh.flush();last_flush=time.monotonic()
                view=cv2.resize(frame,(960,540));panel=np.full((340,960,3),28,np.uint8)
                put(panel,f'Target: {label} | {row["status"]} | calibration {calibrator.progress:.0%} | {elapsed:.1f}s',15,23,.72)
                for i,m in enumerate(models):
                    left=15+(i%3)*315; yoff=(i//3)*136;put(panel,m+(' (adjusted)' if m=='M3C' else ''),left,53+yoff,.65)
                    if m in pred:
                        r=pred[m];icon(panel,r['index']-1,left,65+yoff)
                        put(panel,f'#{r["index"]:02d} / #{r["second_index"]:02d}',left+84,87+yoff,.49)
                        put(panel,f'D1 {r["d1"]:.3f}',left+84,108+yoff,.49)
                        put(panel,f'D2 {r["d2"]:.3f}',left+84,127+yoff,.49)
                        put(panel,f'Margin {r["margin"]:.4f}',left,160+yoff,.54)
                put(panel,'0 Neutral | 1 Happy | 2 Sad | 3 Anger | 4 Surprise | 5 Suspicion | 6 Transition | R reset | Q quit',10,329,.48)
                cv2.imshow('Same input - six models',np.vstack([view,panel]))
                key=cv2.waitKey(1)&0xff; frame_id+=1
                if key in (ord('q'),ord('Q'),27):break
                if key in (ord('r'),ord('R')):
                    segment+=1;label='neutral';calibrator=NeutralCalibrator(a.calibration,28);smoother=EMASmoother(a.alpha,28);base_saved=False;had_face=False
                elif chr(key) in LABELS and LABELS[chr(key)]!=label:
                    label=LABELS[chr(key)];segment+=1
    finally:
        if cap is not None:cap.release()
        detector.close();cv2.destroyAllWindows()
        if out is not None:
            summary(out,rows,tuple(models))
            print('Saved',out)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,default=HERE.parent.parent)
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--calibration',type=int,default=45)
    p.add_argument('--alpha',type=float,default=.30)
    p.add_argument('--mirror',action='store_true',help='flip input before extraction; use only if original app does so')
    p.add_argument('--emoji-dir',type=Path)
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--replay',type=Path,help='classify saved EMA vectors without opening webcam')
    a=p.parse_args()
    if a.calibration<1 or not 0<a.alpha<=1:p.error('invalid calibration or alpha')
    schema=read_schema();models=load_models(schema)
    if a.replay:replay(a.replay,a.out/('replay_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')),models,schema)
    else:run_live(a,schema,models)
if __name__=='__main__':main()

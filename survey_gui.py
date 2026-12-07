"""Local blind survey, one participant at a time. No network access."""
import argparse, csv, json, random
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageOps

FIELDS=['rater_id','subject_id','image_name','selected_emoji']
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def key(r): return r['subject_id'],r['image_name']

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--dataset',default='assets/archive-2/images'); p.add_argument('--rater',required=True,choices=[f'R{i:02d}' for i in range(1, 11)]); a=p.parse_args()
    run=Path(a.run); rootdir=Path(a.dataset).resolve(); man=json.loads((run/'manifest.json').read_text(encoding='utf-8')); emojis=man['emojis']; rows=read(run/'survey_assignment.csv'); rid=a.rater
    paths={}
    for r in rows:
        k=key(r); q=(rootdir/k[0]/k[1]).resolve()
        if not q.is_relative_to(rootdir) or not q.is_file(): raise FileNotFoundError(q)
        paths[k]=q
    dest=run/'real_responses'/f'{rid}.csv'; dest.parent.mkdir(exist_ok=True)
    saved=read(dest) if dest.exists() else []; answers={}
    for r in saved:
        k=key(r)
        if k not in paths or k in answers or r['rater_id']!=rid or r['selected_emoji'] not in emojis: raise ValueError('Invalid existing responses')
        answers[k]=r['selected_emoji']
    rng=random.Random(man['seed']+1000+int(rid[1:])); rng.shuffle(rows)
    # Stable palette within each rater, counterbalanced across raters.
    order=list(range(len(emojis))); rng.shuffle(order)
    root=tk.Tk(); root.title(f'얼굴 표정 이모지 설문 · {rid}'); root.geometry('1060x680'); root.minsize(850,560)
    pos=next((j for j,r in enumerate(rows) if key(r) not in answers),0)
    head=ttk.Label(root,text='사진의 얼굴 표정과 시각적으로 가장 유사한 이모지 하나를 선택해 주세요.',font=('',15,'bold')); head.pack(pady=12)
    progress=tk.StringVar(); ttk.Label(root,textvariable=progress).pack()
    body=ttk.Frame(root,padding=10); body.pack(fill='both',expand=True); left=ttk.Frame(body); left.pack(side='left',fill='both',expand=True); photo=ttk.Label(left,anchor='center'); photo.pack(fill='both',expand=True)
    right=ttk.Frame(body); right.pack(side='right',fill='y'); grid=ttk.Frame(right); grid.pack(pady=12)
    pics=[]; buttons=[]; current=tk.StringVar(); photo_ref=None; usable=False
    def save():
        tmp=dest.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader()
            for r in rows:
                k=key(r)
                if k in answers: w.writerow(dict(rater_id=rid,subject_id=k[0],image_name=k[1],selected_emoji=answers[k]))
        tmp.replace(dest)
    def show():
        nonlocal photo_ref,usable
        k=key(rows[pos]); usable=False
        try:
            with Image.open(paths[k]) as im:
                im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((510,475)); photo_ref=ImageTk.PhotoImage(im)
            photo.configure(image=photo_ref,text=''); usable=True
        except Exception as ex: photo.configure(image='',text=f'사진을 열 수 없습니다: {ex}')
        for b in buttons: b.configure(state='normal' if usable else 'disabled')
        progress.set(f'{pos+1} / {len(rows)}  ·  완료 {len(answers)} / {len(rows)}'); current.set('현재 선택: '+answers.get(k,'미선택'))
    def choose(j):
        nonlocal pos
        if not usable: return
        k=key(rows[pos]); answers[k]=emojis[j]; save()
        if len(answers)==len(rows): show(); messagebox.showinfo('완료','모든 응답을 저장했습니다. 종료하셔도 됩니다.'); return
        pos=next(j for j in [(pos+offset)%len(rows) for offset in range(1,len(rows)+1)] if key(rows[j]) not in answers); show()
    for slot,j in enumerate(order):
        if man['palette']=='png':
            with Image.open(run/'emoji_assets'/f'{j+1:02d}.png') as im:
                im=im.convert('RGBA'); im.thumbnail((57,57)); pic=ImageTk.PhotoImage(im)
            pics.append(pic); b=ttk.Button(grid,image=pic,command=lambda j=j:choose(j))
        else: b=tk.Button(grid,text=emojis[j],font=('Apple Color Emoji',28),command=lambda j=j:choose(j))
        b.grid(row=slot//6,column=slot%6,padx=3,pady=3); buttons.append(b)
    ttk.Label(right,textvariable=current,font=('',14)).pack(pady=8)
    nav=ttk.Frame(right); nav.pack(fill='x')
    def move(d):
        nonlocal pos
        pos=max(0,min(len(rows)-1,pos+d)); show()
    ttk.Button(nav,text='이전',command=lambda:move(-1)).pack(side='left',expand=True,fill='x'); ttk.Button(nav,text='다음',command=lambda:move(1)).pack(side='left',expand=True,fill='x')
    ttk.Button(right,text='저장 후 종료',command=root.destroy).pack(fill='x',pady=12)
    if not messagebox.askokcancel('설문 참여','연구 목적의 표정-이모지 선택 설문입니다. 참여는 자발적이며 언제든 중단할 수 있습니다. 응답은 익명 코드로 로컬 저장됩니다. 연구자의 설명과 동의 절차를 확인하셨다면 진행해 주세요.'): root.destroy(); return
    show(); root.mainloop()
if __name__=='__main__': main()

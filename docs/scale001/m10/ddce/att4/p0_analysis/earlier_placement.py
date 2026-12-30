"""ATT4-P0 analysis (CPU, designer-only, archived P1b/P1a records; nothing on disk is changed and no deployed constant is relaxed).
Would the refused move have passed the unchanged check if earlier objects had landed on target, or been aimed elsewhere?"""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
os.chdir(ROOT);sys.path.insert(0,str(HERE))
import json,glob,math,numpy as np
import aperture_sweep as SW,p1b_opportunity as O
raw={}
for f in glob.glob(SW.S+'roundfinal/w*_P1A.jsonl'):
    r=json.loads(open(f).readline());raw[r['key']]=r
def gc(case,i,st):
    v=O.move_slack(case,O._model(case),i,st,case["refused"]["target"],O.axes(case,i,"interface"))[0]
    return -9 if v is None else v
def gc_old(case,i,st):
    np_,F,F60=O._deployed();m=O._model(case);b=-9
    for ax in O.axes(case,i,'interface'):
        th=st[i][2]+math.radians(ax);b=max(b,F60.clear_slack(m,i,st[i],np.array([math.cos(th),math.sin(th)]),st)[0])
    return b
for lab,key,case in SW.load():
    if lab not in('D04','D07','D08','D09','D12','D13','D14'): continue
    SW.patch(case,None);r=raw[key];i=case['refused']['object'];st=[tuple(s) for s in case['st']]
    tgt={}
    for s,m in zip([s for s in r['episode']['plans'][0]['steps']],r['episode']['moves']): tgt[s['object']]=(tuple(s['target']),s['buffer'])
    now=gc(case,i,st);cmd=[tgt[j][0] if j in tgt else st[j] for j in range(len(st))];plan=gc(case,i,cmd)
    out=[]
    for j,(t,buf) in tgt.items():
        if j==i: continue
        only=[tgt[j][0] if k==j else st[k] for k in range(len(st))]
        best={}
        for R in(.006,.010,.014):
            b=-9
            for rr in(0,.5,1):
                for k in range(16):
                    s2=list(cmd);s2[j]=(t[0]+R*rr*math.cos(k*math.pi/8),t[1]+R*rr*math.sin(k*math.pi/8),t[2]);b=max(b,gc(case,i,s2))
            best[int(R*1000)]=round(1000*b,1)
        out.append((case['names'][j],'buffer' if buf else 'goal','placed off by',round(1000*math.hypot(st[j][0]-t[0],st[j][1]-t[1]),1),'grasp clr if it were on target',round(1000*gc(case,i,only),1),'best clr if aimed within r mm',best))
    print(lab,case['names'][i],'now',round(1000*now,1),'all on target',round(1000*plan,1),*out)

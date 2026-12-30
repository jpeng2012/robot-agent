"""ATT4-P0 analysis (CPU, designer-only, archived P1b/P1a records; nothing on disk is changed and no deployed constant is relaxed).
Goals gained from complete and partial repeats in the final round."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
os.chdir(ROOT);sys.path.insert(0,str(HERE))
import json,glob
from collections import Counter,defaultdict
S='docs/scale001/m10/ddce/att3/p1b/core_evidence/run2_complete/stage/'
pan=json.load(open('docs/scale001/m10/ddce/att3/p1b/p1b_panels.json'))['panels'];K={e['key']:(p,e.get('case')) for p in pan for e in pan[p]}
R={}
for f in glob.glob(S+'roundfinal/w*_P1A.jsonl'):
    for l in open(f): r=json.loads(l);R[r['key']]=r
arms=['B1','C2','K_HX','G_s1_r4','G_s2_r2','G_s3_r1','G_s4_r4']
def g(run,c0):
    x=run if run.get('executed') and run.get('moves') else c0
    return sum(x['goals_end']),all(x['goals_end'])
for p in('development','unexposed'):
    print('==',p)
    for a in arms:
        full=part=rep_f=rep_p=0;m=0;act=0
        for k,(q,_) in K.items():
            if q!=p: continue
            rr=R[k]['branches']['refusal']['runs']
            for t in rr['C0']:
                c0=rr['C0'][t];n0=sum(c0['goals_end']);n,c=g(rr[a][t],c0);d=n-n0
                if rr[a][t].get('executed'): act+=1;m+=len(rr[a][t].get('moves') or [])
                if d>0:
                    if c: full+=d;rep_f+=1
                    else: part+=d;rep_p+=1
        print(a,'goals from complete repeats',full,'(',rep_f,') from partial',part,'(',rep_p,') executed repeats',act,'moves',m)
print('\nD03 joint'); e=R['similar_cycle_571111@nominal']['branches']['refusal']['runtime']['e0']['slack']['candidates'];print(Counter(round(c['joint_rad'],6) for c in e))
x=R['distinct_cycle_560108@clean']['branches']['refusal']['runs']['K_HX']['1']['decision'];print('KHX D05',{k:x.get(k) for k in('nodes','budget_stop','planning_s','why','outcome')},x['plan'].get('reason'))
bs=[];
for k,(p,c) in K.items():
    d=R[k]['branches']['refusal']['runs']['K_HX']['1']['decision'];bs.append((c or k,d.get('nodes'),d.get('budget_stop'),d['plan'].get('action'),d.get('why')))
print('KHX nodes',bs)
kinds=Counter();sz=[]
for a in arms[3:]:
    for k,(p,c) in K.items():
        d=R[k]['branches']['refusal']['runs'][a]['1']['decision'];st=(d.get('plan') or {}).get('steps') or []
        kinds[a,p,'buffer']+=sum(s['buffer'] for s in st);kinds[a,p,'goal']+=sum(not s['buffer'] for s in st)
        kinds[a,p,'queue' if (d.get('p1b') or {}).get('queue') else (d.get('p1b') or {}).get('mode')]+=1
print(dict(kinds))
print('\nunseen: K_HX gains, agent none')
for k,(p,c) in K.items():
    if p!='unexposed': continue
    rr=R[k]['branches']['refusal']['runs'];o=[]
    for a in arms: o.append(a.replace('G_','')+':'+'/'.join(str(g(rr[a][t],rr['C0'][t])[0]-sum(rr['C0'][t]['goals_end'])) for t in('1','2','3')))
    print(k,'missing',sum(not z for z in rr['C0']['1']['goals_end']),'left',R[k]['branches']['refusal']['runtime']['e0']['moves_left'],*o)

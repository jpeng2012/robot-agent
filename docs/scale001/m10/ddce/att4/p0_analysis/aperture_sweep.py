"""ATT4-P0 analysis (CPU, designer-only, archived P1b/P1a records; nothing on disk is changed and no deployed constant is relaxed).
Hypothetical physical apertures: finger reach = 18 mm + min(40 mm, estimated half width + e). Arg `all`: regression and unseen panels."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
os.chdir(ROOT);sys.path.insert(0,str(HERE))
import sys,json,glob,math,types,numpy as np
from multiprocessing import Pool
R=str(ROOT)+'/'
sys.path[:0]=[R+'docs/scale001/m10/ddce/att3/p1b',R+'docs/scale001/m10/ddce/att3/p1a',R]
import p1b_opportunity as O
S=R+'docs/scale001/m10/ddce/att3/p1b/core_evidence/run2_complete/stage/'
TRUE={'cookie_dough':.0242,'ice_cube_m':.0169,'ice_cube_l':.0246,'ice_cube_s':.0151,'sugar_cube':.0141}
OUTER=.018   # planner's own outer finger thickness: 0.058-0.040
def load(every=False):
    out=[]
    if every: return list(others())
    dev={k:c for c,k,_ in O.development_cases()}
    nm={k:cs['names'] for c,k,cs in O.development_cases()}
    for f in sorted(glob.glob(S+'roundfinal/w*_P1A.jsonl')):
        for l in open(f):
            r=json.loads(l)
            if r['key'] in dev:
                out.append((dev[r['key']],r['key'],O.case_from_row(r,nm[r['key']])))
    return sorted(out,key=lambda x:x[0])
def others():
    # regression and formerly agent-unseen cases: object 0 is the round one in every task family; shapes only
    pan=json.load(open(R+'docs/scale001/m10/ddce/att3/p1b/p1b_panels.json'))['panels']
    for p in('regression','unexposed'):
        for e in pan[p]:
            for f in glob.glob(S+'roundfinal/w*_P1A.jsonl'):
                r=json.loads(open(f).readline())
                if r['key']==e['key']:
                    yield e['case'],e['key'],O.case_from_row(r,['cookie_dough','box_b','box_c'])
def patch(case,e):
    """per moved object: finger reach = OUTER + min(40 mm, half width + e). e None: the deployed 58 mm."""
    np_,F,F60=O._deployed()
    M=F60.M
    half=[r if c else r/math.sqrt(2) for r,c in zip(case['rad'],case['cylinder'])]
    def cs(m,i,centre,u,st):
        reach=.058 if e is None else OUTER+min(.040,half[i]+e)
        v,c=np.array([-u[1],u[0]]),np.asarray(centre[:2],float);best=(np.inf,None,None)
        nb=[(j,st[j][0],st[j][1],m.rad[j]) for j in range(m.n) if j!=i]+[('extra',*o) for o in m._f052.obstacles]
        for j,x,y,rj in nb:
            d=np.array([x,y])-c
            for s,p in ((float(np.linalg.norm(d))-(m.rad[i]+rj+M.BODY_GAP_M),'body'),(max(abs(float(d@u))-(reach+rj),abs(float(d@v))-(M.HAND_HALF_M+rj)),'hand')):
                if s<best[0]: best=(s,j,p)
        return best
    F60.clear_slack=cs
    return half
def one(a):
    lab,key,case,e,space=a
    half=patch(case,e); m=O._model(case)
    i=case['refused']['object'];t=case['refused']['target'];st=case['st']
    # refused move: best axis, grasp and place separately
    bg=None
    F60=O._deployed()[2]
    for ax in O.axes(case,i,'interface'):
        th=st[i][2]+math.radians(ax);u=np.array([math.cos(th),math.sin(th)]);th2=th+t[2]-st[i][2];u2=np.array([math.cos(th2),math.sin(th2)])
        g=F60.clear_slack(m,i,st[i],u,st);p=F60.clear_slack(m,i,t,u2,st)
        x=(min(g[0],p[0]),ax,g[0],g[2],p[0],p[2])
        if bg is None or x>bg: bg=x
    seq,c=O.search(case,space,case['moves_left'],budget=400000)
    return lab,key,e,space,dict(moved=case['names'][i],half_est_mm=round(1000*half[i],1),refused=[round(1000*bg[0],1),bg[1],round(1000*bg[2],1),bg[3],round(1000*bg[4],1),bg[5]],
        plan=None if seq is None else [len(seq),round(1000*min(s['clearance_m'] for s in seq),1)],stopped=c['stopped'])
if __name__=='__main__':
    cs=load('all' in sys.argv); J=[(l,k,c,e,'interface') for l,k,c in cs for e in (None,.012,.010,.008,.005)]
    with Pool(20) as p: R_=p.map(one,J,chunksize=1)
    json.dump(R_,open(HERE/('aperture_sweep_all.json' if 'all' in sys.argv else 'aperture_sweep.json'),'w'),indent=0)
    for r in R_: print(r[0],r[1],'e=',r[2],r[4])

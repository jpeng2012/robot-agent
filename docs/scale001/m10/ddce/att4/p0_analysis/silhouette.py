"""ATT4-P0 analysis (CPU, designer-only, archived P1b/P1a records; nothing on disk is changed and no deployed constant is relaxed).
Diagnostic only, NOT a proposed check: which part of the deployed hand rectangle binds, and the gripper's mesh silhouette
(fingers 21 mm wide, outer face up to 66.4 mm at 40 mm opening) against the estimated footprints, inflated by delta."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
os.chdir(ROOT);sys.path.insert(0,str(HERE))
import json,math,numpy as np
import aperture_sweep as SW, p1b_opportunity as O
from multiprocessing import Pool
HH={'cookie_dough':.0239,'ice_cube_m':.0174,'ice_cube_l':.0193,'ice_cube_s':.0144}
def boxpts(x,y,yaw,h):
    c,s=math.cos(yaw),math.sin(yaw);return np.array([[x+a*c-b*s,y+a*s+b*c] for a,b in((-h,-h),(h,-h),(h,h),(-h,h))])
def segd(p,q,a,b):
    # min distance between two segments (2D) with intersection test
    def cr(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    if cr(p,q,a)*cr(p,q,b)<0 and cr(a,b,p)*cr(a,b,q)<0: return 0.
    def pd(x,s,t):
        d=t-s;l=max(0,min(1,float((x-s)@d/(d@d))));return float(np.linalg.norm(x-s-l*d))
    return min(pd(p,a,b),pd(q,a,b),pd(a,p,q),pd(b,p,q))
def inside(P,x): 
    s=[(P[(k+1)%4]-P[k])[0]*(x-P[k])[1]-(P[(k+1)%4]-P[k])[1]*(x-P[k])[0] for k in range(4)];return all(v>=0 for v in s)
def pp(A,B):
    if inside(A,B[0]) or inside(B,A[0]): return -.001
    m=min(segd(A[k],A[(k+1)%4],B[l],B[(l+1)%4]) for k in range(4) for l in range(4)); return m if m>0 else -.001
def pc(A,x,r):
    x=np.array(x)
    if inside(A,x): return -r
    d=min(segd(A[k],A[(k+1)%4],x,x+1e-9) for k in range(4));return d-r
def fingers(c,u,ap,outer=.0265):
    v=np.array([-u[1],u[0]]);out=[]
    for s in(1,-1):
        a,b=ap-.0005,ap+outer
        P=[c+s*u*a-v*.0105,c+s*u*b-v*.0105,c+s*u*b+v*.0105,c+s*u*a+v*.0105]
        out.append(np.array(P if s==1 else P[::-1]))
    return out
def exact(case,i,centre,u,st,ap,half):
    c=np.asarray(centre[:2],float);best=9.
    F=fingers(c,u,ap)
    for j in range(len(st)):
        if j==i: continue
        for P in F:
            d=pc(P,st[j][:2],case['rad'][j]) if case['cylinder'][j] else pp(P,boxpts(st[j][0],st[j][1],st[j][2],half[j]))
            best=min(best,d)
    for x,y,r in case['obstacles']:
        for P in F: best=min(best,pc(P,(x,y),r))
    return best
def install(case,mode,delta,e):
    np_,F,F60=O._deployed();half=SW.patch(case,e)
    if mode=='rect': return half
    M=F60.M
    def cs(m,i,centre,u,st):
        c=np.asarray(centre[:2],float);b=9.
        nb=[(st[j][0],st[j][1],m.rad[j]) for j in range(m.n) if j!=i]+list(m._f052.obstacles)
        b=min(float(np.hypot(x-c[0],y-c[1]))-(m.rad[i]+r+M.BODY_GAP_M) for x,y,r in nb)     # body gap unchanged
        if b<-.005: return (b,None,'body')
        ap=.040 if e is None else min(.040,half[i]+e)
        x=exact(case,i,centre,u,st,ap,half)-delta
        return (min(b,x),None,'body' if b<x else 'hand')
    F60.clear_slack=cs; return half
def one(a):
    lab,key,case,mode,delta,e=a
    half=install(case,mode,delta,e);F60=O._deployed()[2];m=O._model(case)
    i=case['refused']['object'];t=case['refused']['target'];st=case['st'];b=None
    for ax in O.axes(case,i,'interface'):
        th=st[i][2]+math.radians(ax);u=np.array([math.cos(th),math.sin(th)]);th2=th+t[2]-st[i][2];u2=np.array([math.cos(th2),math.sin(th2)])
        g=F60.clear_slack(m,i,st[i],u,st);p=F60.clear_slack(m,i,t,u2,st);x=(min(g[0],p[0]),ax,g[0],g[2],p[0],p[2])
        if b is None or x>b: b=x
    seq,c=O.search(case,'library',case['moves_left'],budget=4000)
    return lab,mode,delta,e,[round(1000*b[0],1),b[1],round(1000*b[2],1),b[3],round(1000*b[4],1),b[5]],None if seq is None else round(1000*min(s['clearance_m'] for s in seq),1),c['stopped']
if __name__=='__main__':
    al='all' in sys.argv;cs=SW.load(True) if al else [x for x in SW.load() if x[0] in('D04','D07','D08','D09','D12','D13','D14','D05','D06')]
    J=[(*x,'exact',d,e) for x in cs for d in(.0,.005,.008) for e in(None,.008)]
    with Pool(20) as p: R=list(p.imap(one,J))
    json.dump(R,open(HERE/('silhouette_all.json' if al else 'silhouette.json'),'w'),indent=0)
    for r in R: print(*r)
    # which direction of the rectangle binds, on the refused grasp
    for lab,key,case in ([] if al else cs):
        np_,F,F60=O._deployed();i=case['refused']['object'];st=case['st']
        for ax in ((0.,90.) if not case['cylinder'][i] else (0.,30.,60.,90.,120.,150.)):
            th=st[i][2]+math.radians(ax);u=np.array([math.cos(th),math.sin(th)]);v=np.array([-u[1],u[0]]);o=[]
            for j,x,y,r in [(case['names'][j],*st[j][:2],case['rad'][j]) for j in range(len(st)) if j!=i]+[('extra',*q) for q in case['obstacles']]:
                d=np.array([x,y])-np.array(st[i][:2]);U=abs(d@u)-.058-r;V=abs(d@v)-.030-r;B=np.linalg.norm(d)-case['rad'][i]-r-.010
                if max(U,V)<0 or B<0: o.append(f"{j}: along {1000*U:.1f} across {1000*V:.1f} body {1000*B:.1f}")
            print(lab,case['names'][i],ax,o)

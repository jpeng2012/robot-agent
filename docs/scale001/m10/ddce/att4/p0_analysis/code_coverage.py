"""ATT4-P0 analysis (CPU, designer-only, archived P1b/P1a records; nothing on disk is changed and no deployed constant is relaxed).
Line coverage of the four pinned artifacts on the 15 archived development views."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
os.chdir(ROOT);sys.path.insert(0,str(HERE))
import sys,json,glob,ast
S='docs/scale001/m10/ddce/att3/p1b/core_evidence/run2_complete/stage/round0/'
pan=json.load(open('docs/scale001/m10/ddce/att3/p1b/p1b_panels.json'))['panels']['development'];C={e['key']:e['case'] for e in pan}
V={C[f.split('/')[-1][:-14].replace('__','@')]:json.load(open(f))['view'] for f in glob.glob(S+'*.snapshot.json')}
SRC={}
for r,l in((4,'G_s1_r4'),(2,'G_s2_r2'),(1,'G_s3_r1'),(4,'G_s4_r4')):
    a=json.load(open(S.replace('round0','round%d'%r)+'artifacts.json'));L=a if isinstance(a,list) else a.get('artifacts',a)
    SRC[l]=[x['code'] for x in (L if isinstance(L,list) else L.values()) if x.get('label')==l][0]
def fn_ranges(t): return [(n.name,n.lineno,n.end_lineno) for n in ast.walk(t) if isinstance(n,ast.FunctionDef)]
from multiprocessing import Pool
def run(a):
    lab,c=a; src=SRC[lab]; code=compile(src,lab,'exec'); hit=set()
    def tr(fr,ev,arg):
        if fr.f_code.co_filename!=lab: return None
        hit.add(fr.f_lineno); return tr
    g={};sys.settrace(tr);exec(code,g);out=g['intervene'](V[c]);sys.settrace(None)
    return lab,c,sorted(hit),{k:(len(v) if isinstance(v,(list,dict)) else v) for k,v in out.items() if k not in('schema','view_id')}
if __name__=='__main__':
    L=['G_s1_r4','G_s2_r2','G_s3_r1','G_s4_r4'];R={}
    with Pool(20) as p:
        for l,c,h,o in p.imap_unordered(run,[(l,c) for l in L for c in sorted(V)]): R[l,c]=(set(h),o)
    for l in L:
        src=SRC[l];t=ast.parse(src)
        co=compile(src,l,'exec');lines=set()
        def w(c):
            lines.update(x[2] for x in c.co_lines() if x[2]); [w(k) for k in c.co_consts if hasattr(k,'co_code')]
        w(co)
        al=set().union(*[R[l,c][0] for c in V]);solved={c for c in V if R[l,c][1].get('apply')}
        print(l,'exec lines',len(lines),'hit any',len(al&lines),round(len(al&lines)/len(lines),2),'applied',sorted(solved))
        jm=[c for c in V if 'oint' in str(R[l,c][1].get('note'))]; print('  joint branch',jm)
        only=set().union(*[R[l,c][0] for c in jm]) - set().union(*[R[l,c][0] for c in V if c not in jm]) if jm else set()
        print('  lines only in joint-margin branch',len(only&lines))
        for n,a,b in fn_ranges(t):
            r=[x for x in lines if a<x<=b]; 
            if r and sum(x in al for x in r)/len(r)<.6: print('  low cover',n,sum(x in al for x in r),len(r))
        for c in sorted(V): print('   ',c,R[l,c][1])

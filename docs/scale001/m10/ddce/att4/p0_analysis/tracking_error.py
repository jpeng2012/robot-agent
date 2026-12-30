"""ATT4-P0 analysis (CPU, designer-only, archived P1b/P1a records; nothing on disk is changed and no deployed constant is relaxed).
Centring errors of the frozen grasp policy and of the estimate, from archived moves."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
os.chdir(ROOT);sys.path.insert(0,str(HERE))
import json,glob,numpy as np
from collections import Counter
S='docs/scale001/m10/ddce/att3/p1b/core_evidence/run2_complete/stage/'
P=[];U={}
for f in glob.glob(S+'round*/w*_P1A.jsonl'):
    for l in open(f):
        r=json.loads(l)
        mv=list((r.get('episode') or {}).get('moves') or [])
        b=(r.get('branches') or {}).get('refusal')
        if b:
            for a,xs in b['runs'].items():
                for q,x in xs.items():
                    if not x.get('alias_of'): mv+= [m for m in (x.get('moves') or []) if isinstance(m,dict)]
        P+=mv
E=[m for m in P if 'skill_a' in m]
print(len(P),len(E)); print(json.dumps(P[-1])[:700])
u=list({json.dumps([m['skill_a'],m.get('pre_grasp_error')],sort_keys=True):m for m in E}.values()); print('unique with skill detail',len(u))
def q(v): v=np.array([x for x in v if x is not None],float);return dict(n=len(v),p50=round(1000*np.percentile(v,50),1),p95=round(1000*np.percentile(v,95),1),max=round(1000*v.max(),1))
print('skillA pos_err',q([m['skill_a'].get('pos_err_m') for m in u]))
print('pre_grasp xy',q([np.hypot(*m['pre_grasp_error'][:2]) for m in u if m.get('pre_grasp_error')]))
print('moved in grasp',q([m['held']['object_moved_in_grasp_m'] for m in u if m.get('held')]))
print('err closing',q([abs(m['held']['error_along_closing_m']) for m in u if m.get('held')]))
print(Counter(str(m.get('stop')) for m in P)); print(Counter(m.get('complete') for m in P))

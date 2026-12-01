"""Run the three calculations on the two pilot cases and write results/pilot.json.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/pilot.py

The pilot cases are the two two-target systems of cases.json with phase
"pilot"; they are not among the sixteen benchmark cases. For each of them the
record holds

    derivative_bound  the derivative bounds of bound.py on the source box
    generic           the exact-rational branch-and-bound of generic_interval.py,
                      with at most 16 boxes and 0.5 s
    rectangle         the calibrated rectangle, as reported by refinement.py

and the CPU and wall-clock time of the three together. The script rewrites
results/pilot.json. Against the stored file the timing fields change, and
`generic.trajectory` lists every intermediate report where the stored file
lists two of them; all other values are reproduced exactly.
"""
import time,json
from common import ROOT,refinement,read,atomic
from bound import derivative_bounds
from generic_interval import solve
settings=read(ROOT/'experiments/benchmark_config.json')['refinement_settings']
rows=[]
for c in read(ROOT/'experiments/cases.json'):
 if c['observation']['phase']!='pilot':continue
 t=time.process_time();w=time.perf_counter();st=refinement.initialize(c['observation'],settings)
 eps=derivative_bounds(c['l'],c['u'],c['x'],c['xp'],c['a_bounds'],c['targets'])
 g=solve(c,wall_cap=.5,max_leaves=16)
 rows.append({'id':c['id'],'derivative_bound':eps,'generic':g,'rectangle':refinement.snapshot(st,1),'cpu_seconds':time.process_time()-t,'wall_seconds':time.perf_counter()-w})
atomic(ROOT/'results/pilot.json',rows)
print(json.dumps({'pilot':[{'id':r['id'],'epsilon':r['derivative_bound']['epsilon_by_target'],'C_gap':r['generic']['maximum_gap']} for r in rows]},indent=2))

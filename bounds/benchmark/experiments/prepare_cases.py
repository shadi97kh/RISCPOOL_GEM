"""Generate cases.json, the inputs of the benchmark.

Usage, from the repository root (refuses to run if cases.json exists):

    python3 bounds/benchmark/experiments/prepare_cases.py

Sixteen benchmark cases:

    twelve small synthetic systems with 2, 3 and 5 targets, in an informative
    regime (noise SD 0.05, calibration factor 3) and a weak, noisy regime
    (noise SD 0.2, calibration factor 1.01), two seeds each;
    four ten-target observations taken from bounds/refinement/inputs/observed.jsonl
    (fixtures 0 and 1, replicate 2, at noise SD 0.05 with factor 3 and at noise
    SD 0.2 with factor 1.25).

Two further two-target systems with their own seed (phase "pilot") are used
for checks and are not benchmark cases. Each case stores the observation and
the feasible set derived from it: the source box l, u and the calibration
interval ci at level 0.025 each, with the prior scale bounds. The cases are
chosen from inputs alone; no method output is read.
"""
import json
import numpy as np
from scipy.special import logit
from common import ROOT,I,atomic
out=ROOT/'experiments/cases.json'
if out.exists():raise SystemExit('cases.json exists; remove it to generate the cases again')
repo=ROOT.parents[1]
cases=[]
def make(n,rep,regime,phase):
 seed=2026092900+n*100+rep+(50000 if phase=='pilot' else 0);rng=np.random.default_rng(seed)
 q=rng.uniform(.25,.7,n);x=rng.uniform(.5,1.5,n);xp=x*np.array([2 if i%2==0 else .5 for i in range(n)])
 sigma=.05 if regime=='informative' else .2;factor=3. if regime=='informative' else 1.01
 xc=x*factor;a=1.
 z=logit(q)+sigma*rng.normal(size=n);yc=I.solve_shift(q,x,xc,a)['response'][0];zc=float(logit(yc)+sigma*rng.normal())
 o={'id':f'{phase}_n{n}_{regime}_{rep}','fixture':rep,'replicate':rep,'sigma':sigma,'factor':factor,'pattern':'broad','cal_target':0,'targets':list(range(min(n,3))),'z':z.tolist(),'z_cal':zc,'a_bounds':[.2,5.],'x':x.tolist(),'xcal':xc.tolist(),'xp':xp.tolist(),'phase':phase}
 return o
for n in [2,3,5]:
 for regime in ['informative','weak_high_noise']:
  for rep in [0,1]:cases.append({'regime':regime,'origin':'small synthetic system generated for this benchmark; seed and input design fixed before the methods were compared','observation':make(n,rep,regime,'final')})
source=repo/'bounds/refinement/inputs/observed.jsonl'
records=[json.loads(line) for line in source.read_text().splitlines()]
for fixture in [0,1]:
 for sigma,factor,regime in [(.05,3.,'informative'),(.2,1.25,'weak_high_noise')]:
  o=next(r for r in records if r['phase']=='final' and r['fixture']==fixture and r['replicate']==2 and r['sigma']==sigma and r['factor']==factor)
  cases.append({'regime':regime,'origin':'ten-target observation of the refinement study; fixture and replicate selected without reference to method outputs','source_id':o['id'],'observation':dict(o,id=f"final_saved10_{fixture}_{regime}")})
for regime in ['informative','weak_high_noise']:cases.append({'regime':regime,'origin':'small synthetic system with a separate seed, used for checks only','observation':make(2,99,regime,'pilot')})
for c in cases:
 o=c['observation'];ci=I.simultaneous_logit_intervals(o['z'],o['sigma'],.025);cc=I.simultaneous_logit_intervals([o['z_cal']],o['sigma'],.025)
 c.update(id=o['id'],n=len(o['x']),l=ci['lower'],u=ci['upper'],ci=[cc['lower'][0],cc['upper'][0]],**{k:o[k] for k in ['x','xcal','xp','a_bounds','cal_target','targets']})
atomic(out,cases)
print('Wrote',len(cases),'cases, of which two are pilot cases')

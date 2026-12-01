"""Select the refinement inputs from the calibration panel.

Usage, from the repository root:

    python3 bounds/refinement/code/prepare.py

Reads the raw output of the calibration panel
(bounds/panel/results/A_full/replicates.jsonl and fixture_<i>.json) and keeps
the records with the broad intervention pattern and the fixtures, noise levels,
calibration factors and replicates listed in config.json. It writes

    inputs/observed.jsonl        what the inference is given: the noisy source
                                 profile z, the noisy calibration readout
                                 z_cal, the noise level, the abundances and
                                 the prior scale bounds
    inputs/evaluation_only.json  per observation, the simulated true responses
                                 and the calibrated rectangle saved by the
                                 panel, used only to score the reports

If inputs/observed.jsonl exists it is not rewritten; the script checks that it
equals what would be written. The script also checks that the six conditions of
a fixture and replicate share the same standardized noise draws.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import logit
R=Path(__file__).resolve().parents[1];PANEL=R.parent/'panel/results/A_full'
def write(p,j):p.write_text(json.dumps(j,indent=2,allow_nan=False))
C=json.loads((R/'config.json').read_text())
fixtures={i:json.loads((PANEL/f'fixture_{i}.json').read_text()) for i in C['fixtures']}
rows=[];evals={};pairing={};allcount=0
for line in (PANEL/'replicates.jsonl').open():
 r=json.loads(line);allcount+=1
 v=r['values']
 if v['pattern']!='broad' or v['factor'] not in C['factors'] or v['sigma'] not in C['sigmas'] or v['replicate'] not in C['pilot_replicates']+C['final_replicates']:continue
 assert r['status']=='OK';fi=v['fixture'];f=fixtures[fi];assert v['targets']==[0,3,7] and v['cal_target']==[0,3,7][fi%3]
 xc=(np.asarray(f['x'])*v['factor']).tolist()
 row={k:v[k] for k in ['fixture','replicate','sigma','factor','pattern','cal_target','targets','z','z_cal','a_bounds']}
 row.update(id=r['id'],x=f['x'],xcal=xc,xp=f['xp'],phase='pilot' if v['replicate']<2 else 'final')
 rows.append(row);evals[r['id']]={'truth':v['truth'],'saved_baseline':next(m for m in v['methods'] if m['method']=='noisy_calibration')}
 key=(fi,v['replicate']);e=np.r_[(np.asarray(v['z'])-logit(f['q']))/v['sigma'],(v['z_cal']-logit(v['cal_truth']))/v['sigma']]
 if key in pairing:assert np.max(np.abs(e-pairing[key]))<1e-11
 else:pairing[key]=e
assert len(rows)==660 and sum(v['phase']=='final' for v in rows)==600 and len(pairing)==110
rows.sort(key=lambda v:(v['replicate'],v['fixture'],v['sigma'],v['factor']))
out=''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows)
p=R/'inputs/observed.jsonl'
if p.exists():assert p.read_text()==out
else:p.write_text(out)
write(R/'inputs/evaluation_only.json',evals)
print('Prepared 60 pilot and 600 final observations from',allcount,'panel records; shared noise draws verified.')

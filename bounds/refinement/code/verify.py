"""Deterministic checks of the refinement on small hand-made observations.

Usage, from the repository root:

    python3 bounds/refinement/code/verify.py

Checks that the refined interval is nested in the rectangle interval, that grid
points satisfying the calibration constraint stay inside the retained sub-boxes
and their responses inside the refined interval, that witnesses solve the
equilibrium equation, the special case of calibration abundances equal to the
source abundances, agreement of the compatible scale interval with a direct
calculation for an exactly known source, and the handling of incompatible,
invalid and numerically failing inputs and of an interrupted split. The report
is printed and written to results/verification.json. These are numerical
checks in float64, not a proof.
"""
import time,json,copy,itertools
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.special import logit
import refinement as F
from riscpool import identification as I
from riscpool import identification_reporting as R
ROOT=Path(__file__).resolve().parents[1];cfg=json.loads((ROOT/'config.json').read_text());checks={}
def save(p,j):p.write_text(json.dumps(I.json_safe(j),indent=2,allow_nan=False))
def obs(q,x,xc,xp,ct,sigma=.15,zcal=None):
 return dict(id='verification',fixture=0,replicate=0,sigma=sigma,factor=1.,pattern='broad',cal_target=ct,targets=list(range(len(q))),z=logit(q).tolist(),z_cal=float(logit(q[ct]) if zcal is None else zcal),a_bounds=[.1,4.],x=x,xcal=xc,xp=xp,phase='verify')
try:
 o=obs([.4,.6,.5],[1.,2.,3.],[1.5,3.,4.5],[2.,1.,4.],0,zcal=logit(.32));st=F.initialize(o,cfg);base=F.intervals(st)
 assert st['status']=='interval';F.advance(o,st,8,cfg);after=F.intervals(st)
 assert np.all(np.array(after[0])>=base[0]) and np.all(np.array(after[1])<=base[1]);checks['nested_eight_leaf_refinement']=True
 l=np.array(st['original_l']);u=np.array(st['original_u']);retained=0
 for q in itertools.product(*zip(l,(l+u)/2,u)):
  for a in [.1,np.sqrt(.4),4.]:
   c=F.physical(q,a,o['x'],o['xcal'])[0][0]
   if st['ci'][0]<=c<=st['ci'][1]:
    assert any(np.all(np.array(q)>=np.array(v['l'])-1e-14) and np.all(np.array(q)<=np.array(v['u'])+1e-14) and v['a'][0]-1e-8<=a<=v['a'][1]+1e-8 for v in st['leaves'])
    y=F.physical(q,a,o['x'],o['xp'])[0];assert np.all(y>=np.array(after[0])-1e-9) and np.all(y<=np.array(after[1])+1e-9);retained+=1
 assert retained>0;checks['deterministic_feasible_point_retention']=retained
 for w in st['wlow']+st['whigh']:
  assert w is not None
  assert max(w['calibration_physical']['scaled_residual'],w['future_physical']['scaled_residual'])<1e-10
  y=F.physical(w['q'],w['a'],o['x'],o['xp'])[0];assert np.max(abs(y-w['future_response']))<1e-12
 checks['equilibrium_equation_witnesses_calibration_and_future']=6
 gl,gu=F.gaps(st);assert min(gl+gu)>=-1e-10;checks['loss_bracket_order']=True
 no=obs([.5],[1.],[1.],[2.],0,sigma=.2,zcal=logit(.55));ns=F.initialize(no,cfg)
 nlo,nhi=F.intervals(ns);qlo=max(ns['original_l'][0],ns['ci'][0]);qhi=min(ns['original_u'][0],ns['ci'][1]);exact=I.response_bounds_box([qlo],[qhi],[1.],[2.],[.1,4.])['targets'][0]
 assert abs(nlo[0]-exact['lower'])<1e-8 and abs(nhi[0]-exact['upper'])<1e-8
 assert nhi[0]-nlo[0]<ns['baseline_upper'][0]-ns['baseline_lower'][0];F.advance(no,ns,128,cfg);assert len(ns['leaves'])==1 and ns['stop_reason']=='endpoint_tolerance';checks['exact_no_op_source_intersection_and_early_stop']=True
 q=[.4,.6];x=[2.,3.];xc=[4.,6.];ab=[.1,10.];ci=[.23,.27]
 cc=R.calibration_scale_box(q,q,x,xc,ab,0,ci);oracle=I.calibrate_interval(q,x,xc,0,ci)
 assert cc['status']=='interval' and oracle['status']!='empty'
 aa=[max(ab[0],oracle['lower']),min(ab[1],oracle['upper'])]
 assert cc['lower']<=aa[0]+1e-7 and cc['upper']>=aa[1]-1e-7 and max(abs(np.log(np.asarray([cc['lower'],cc['upper']])/aa)))<3e-6
 checks['exact_source_calibration_reference']=True
 bad=obs([.5],[1.],[1.],[2.],0,sigma=.01,zcal=4.);bs=F.initialize(bad,cfg);assert bs['status']=='empty';checks['incompatible_is_empty']=True
 z=copy.deepcopy(o);z['truth']=[.1]*3
 try:F.initialize(z,cfg);raise AssertionError('hidden input accepted')
 except I.InvalidInput:checks['hidden_input_rejected']=True
 z=copy.deepcopy(o);z['xcal']=[0.,0.,0.]
 try:F.initialize(z,cfg);raise AssertionError('invalid design accepted')
 except I.InvalidInput:checks['invalid_inputs_remain_errors']=True
 with patch.object(I,'_root',side_effect=I.NumericalFailure('verification refusal')):
  fs=F.initialize(o,cfg);assert fs['status']=='fallback' and F.intervals(fs)==([0.]*3,[1.]*3)
 checks['baseline_numerical_refusal_full_range']=True
 rs=F.initialize(o,cfg);original=copy.deepcopy(rs['leaves'])
 with patch.object(R,'calibration_scale_box',side_effect=I.NumericalFailure('child unresolved')):F.advance(o,rs,8,cfg)
 assert rs['leaves'][0]['l']==original[0]['l'] and F.intervals(rs)==(original[0]['lower'],original[0]['upper']);checks['unresolved_child_retains_parent']=True
 es=F.initialize(o,cfg);before=copy.deepcopy(es['leaves'])
 def stop():raise F.BudgetStop('verification stop')
 try:F.advance(o,es,8,cfg,stop)
 except F.BudgetStop:pass
 assert es['leaves']==before;checks['cpu_exhaustion_retains_parent']=True
 es=F.initialize(o,cfg);F.advance(o,es,1,cfg);assert len(es['leaves'])==1 and es['stop_reason']=='leaf_budget';checks['leaf_budget_exhaustion_returns_current_enclosure']=True
 # An unexpected exception must propagate, not be turned into a fallback report.
 with patch.object(R,'calibration_scale_box',side_effect=RuntimeError('programming defect')):
  try:F.advance(o,es,8,cfg);raise AssertionError('programming defect swallowed')
  except RuntimeError as e:assert str(e)=='programming defect'
 checks['programming_errors_propagate']=True
 report=dict(status='PASS',checks=checks,checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='Deterministic numerical checks, not proof or formal outward certification')
 save(ROOT/'results/verification.json',report);print(json.dumps(report,indent=2))
except Exception:
 save(ROOT/'results/verification.json',dict(status='FAILED',completed_checks=checks));raise

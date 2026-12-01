"""Deterministic checks of the formulas and of the benchmark methods.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/verify_math.py

Five groups of checks, each reported as pass or fail with its evidence:

    the derivative bounds of bound.py against the analytic Jacobian and finite
    differences of directly solved responses, at sampled points;
    exact rational reference cases for the equilibrium equation and for the
    rational interval enclosure of generic_interval.py;
    the sign conventions of the two root equations of the box bounds, and the
    bound of each target against directly solved responses at its extremizer;
    splitting in refinement.py: feasible points found before a split remain
    inside the retained sub-boxes and the refined interval, and a failure in
    the second child leaves the parent unchanged;
    the states reported by generic_interval.solve for malformed, incompatible,
    interrupted and numerically failing inputs.

The report is printed and written to results/verification.json; the exit
status is 0 only if every check passes. Checks at sampled points are
diagnostics, not proofs.
"""
import copy,json,time,math,traceback
from fractions import Fraction as F
import numpy as np
from scipy.optimize import brentq
from common import ROOT,I,R,refinement,read,atomic
from bound import derivative_bounds
import generic_interval as G

START=time.perf_counter();CHECKS=[]
CFG=read(ROOT/'experiments/benchmark_config.json')['refinement_settings']

def checked(name,fn):
 t=time.perf_counter()
 try:
  evidence=fn();CHECKS.append(dict(name=name,status='pass',wall_seconds=time.perf_counter()-t,evidence=evidence))
 except Exception as e:
  CHECKS.append(dict(name=name,status='fail',wall_seconds=time.perf_counter()-t,error=repr(e),traceback=traceback.format_exc()))

def physical(q,a,x,p):
 q=np.asarray(q);x=np.asarray(x);p=np.asarray(p);K=a*(1-q)/q;M=float(a+x@q)
 def f(t):return float(t+p@(t/(K+t))-M)
 fp=brentq(f,0,M,xtol=1e-14,rtol=1e-14)
 y=fp/(K+fp)
 assert abs(f(fp))<2e-12*max(1,M)
 return y,fp/a

def derivatives():
 rng=np.random.default_rng(2026092901);worst_fd=0.;min_margin=math.inf;seen=0
 for n in [2,3,5]:
  l=np.linspace(.15,.35,n);u=l+.22;x=np.linspace(.4,1.2,n);xp=x*np.resize([2.,.4,1.2],n)
  if n==5:x[1]=0.;xp[3]=0.
  b=derivative_bounds(l,u,x,xp,[.25,2.]);C=np.asarray(b['C'])
  for _ in range(6):
   q=l+(.1+.8*rng.random(n))*(u-l);a=float(.25+1.75*rng.random());y,r=physical(q,a,x,xp)
   d=1+(r-1)*q;v=r/d**2;w=q*(1-q)/d**2;D=a+xp@w
   jac=np.diag(v)+np.outer(w,x-xp*v)/D
   direct=np.diag(jac)
   cancelled=(v*(a+xp@w-xp*w)+x*w)/D
   assert np.max(abs(direct-cancelled))<5e-13 and np.all(cancelled>0)
   h=2e-6;fd=np.empty((n,n))
   for k in range(n):
    e=np.zeros(n);e[k]=h
    fd[:,k]=(physical(q+e,a,x,xp)[0]-physical(q-e,a,x,xp)[0])/(2*h)
   err=float(np.max(abs(fd-jac)));worst_fd=max(worst_fd,err);assert err<2e-7
   margin=float(np.min(C-abs(jac)));min_margin=min(min_margin,margin);assert margin>=-1e-12
   assert b['root_range'][0]-1e-12<=r<=b['root_range'][1]+1e-12
   assert D>=b['D_lower']-1e-12;seen+=1
 # Unchanged abundances and a nearly unchanged case: no 1/(r-1) singularity.
 for factor in [1.,1.+1e-9]:
  x=np.array([0.,1.,2.]);xp=x*factor;q=np.array([.2,.4,.7])
  b=derivative_bounds(q-.02,q+.02,x,xp,[.1,2.])
  assert np.all(np.isfinite(b['C']))
  if factor==1.:assert b['C']==np.eye(3).tolist()
 return dict(points=seen,dimensions=[2,3,5],maximum_finite_difference_error=worst_fd,
             minimum_analytic_bound_margin=min_margin,
             scope='Directly solved equilibrium roots and finite differences; diagnostics only, not a proof of uniformity')

def exact_references():
 q=F(1,2);x=F(1);xp=F(2);rows=[]
 for a,fp,yp,M in [(F(1,3),F(1,6),F(1,3),F(5,6)),(F(10,7),F(15,14),F(3,7),F(27,14))]:
  K=a*(1-q)/q
  assert a+x*q==M and fp+xp*fp/(K+fp)==M and fp/(K+fp)==yp
  lo,hi=G.responses([q],[q],[a,a],[x],[xp],[0],steps=56)
  assert lo[0]<=yp<=hi[0] and float(hi[0]-lo[0])<1e-14
  rows.append(dict(a=str(a),exact_response=str(yp),certified_reference_width=float(hi[0]-lo[0])))
 qvec=[F(1,4),F(3,5)];xvec=[F(0),F(2)];a=F(3,4)
 lo,hi=G.responses(qvec,qvec,[a,a],xvec,xvec,[0,1],steps=56)
 assert all(l<=q<=u for l,q,u in zip(lo,qvec,hi))
 ex=I.calibrate_exact([.5],[1.],[2.],0,1/3)
 assert ex['status']=='identified' and abs(ex['a']-1/3)<1e-12
 eps=derivative_bounds([.5],[.5],[1.],[2.],[1/3,10/7])['epsilon_by_target'][0]
 assert eps==0 and F(3,7)-F(1,3)==F(2,21)
 return dict(exact_physical_models=rows,no_op_reference=True,exact_source_calibration_scale=ex['a'],
             projection_enlargement_counterexample={'epsilon_source':eps,'upper_error':'2/21'},
             scope='Rational physical equations and rational interval reference; the exact projection excludes the second model')

def orientation_and_targets():
 l=np.array([.2,.4,.3]);u=np.array([.6,.8,.7]);x=np.array([1.,2.,.5]);xp=np.array([3.,.4,1.]);ab=[.2,3.]
 sh=I.shift_bounds_box(l,u,x,xp,ab)
 el=I.residual_envelopes(sh['lower'],l,u,x,xp,ab);eu=I.residual_envelopes(sh['upper'],l,u,x,xp,ab)
 assert abs(el['maximum'])<2e-9 and abs(eu['minimum'])<2e-9
 assert el['minimum']<=el['maximum']+1e-12 and eu['maximum']>=eu['minimum']-1e-12
 rr=I.response_bounds_box(l,u,x,xp,ab)
 coarse_low=I.transport(l,sh['lower']);coarse_high=I.transport(u,sh['upper']);gains=[]
 maxres=0.
 for row in rr['targets']:
  j=row['target_index'];assert row['lower']>=coarse_low[j]-1e-10 and row['upper']<=coarse_high[j]+1e-10
  gains.append(float((coarse_high[j]-coarse_low[j])-(row['upper']-row['lower'])))
  for key,endpoint,qend in [('lower_witness','lower',l[j]),('upper_witness','upper',u[j])]:
   w=row[key];assert w['q'][j]==qend
   y,_=physical(w['q'],w['a'],x,xp);err=abs(y[j]-row[endpoint]);maxres=max(maxres,err);assert err<1e-9
 assert max(gains)>1e-5
 return dict(lower_root_equation='H_max=0',upper_root_equation='H_min=0',
             lower_Hmax=el['maximum'],upper_Hmin=eu['minimum'],
             target_width_reductions_vs_global_shift=gains,physical_endpoint_error=maxres,
             scope='Float diagnostic plus independently solved original equations; not outward certification')

def splitting():
 c=next(c for c in read(ROOT/'experiments/cases.json') if c['observation']['phase']=='pilot')
 o=c['observation'];cfg=dict(CFG,endpoint_gap_tolerance=0.)
 st=refinement.initialize(o,cfg);assert st['status']=='interval'
 before=copy.deepcopy(st['leaves'][0]);ws=[copy.deepcopy(w) for w in st['wlow']+st['whigh'] if w]
 assert ws
 refinement.advance(o,st,3,cfg)
 assert st['status']=='interval' and st['splits']>0
 for w in ws:
  q=np.asarray(w['q']);a=w['a'];assert any(np.all(q>=np.asarray(b['l'])-1e-10) and np.all(q<=np.asarray(b['u'])+1e-10) and b['a'][0]-1e-9<=a<=b['a'][1]+1e-9 for b in st['leaves'])
 lo,hi=refinement.intervals(st)
 assert all(v>=p-1e-12 for v,p in zip(lo,before['lower'])) and all(v<=p+1e-12 for v,p in zip(hi,before['upper']))
 for w in ws:assert all(a-1e-9<=y<=b+1e-9 for a,y,b in zip(lo,w['future_response'],hi))
 # Make the scale calculation of the second child fail: the parent must stay as it was.
 failed=refinement.initialize(o,cfg);parent=copy.deepcopy(failed['leaves'][0]);original=refinement.R.calibration_scale_box;calls=[0]
 def injected(*a,**kw):
  calls[0]+=1
  if calls[0]==2:raise I.NumericalFailure('injected second-child failure')
  return original(*a,**kw)
 try:
  refinement.R.calibration_scale_box=injected;refinement.advance(o,failed,2,cfg)
 finally:refinement.R.calibration_scale_box=original
 assert failed['unresolved_transactions']==1 and failed['splits']==0 and len(failed['leaves'])==1
 for key in ['id','l','u','a','lower','upper']:assert failed['leaves'][0][key]==parent[key]
 return dict(pilot_id=c['id'],known_witnesses_retained=len(ws),completed_splits=st['splits'],
             failed_transaction_parent_retained=True,scope='Numerical saved-witness membership tolerances, not exact feasible-point certificates')

def generic_states():
 case=dict(l=[.25],u=[.75],x=[1.],xcal=[2.],xp=[3.],a_bounds=[.25,2.],ci=[.001,.999],targets=[0],cal_target=0)
 malformed=copy.deepcopy(case);malformed['l']=[0.]
 try:G.solve(malformed);raise AssertionError('malformed input did not raise')
 except ValueError:pass
 empty=copy.deepcopy(case);empty.update(l=[.25],u=[.25],xcal=[1.],a_bounds=[1.,1.],ci=[.8,.9])
 er=G.solve(empty,wall_cap=2.,max_leaves=2);assert er['status']=='empty' and er['stop_reason']=='incompatible_set'
 def interrupted():raise G.Deadline()
 ur=G.solve(case,external_check=interrupted);assert ur['status']=='unresolved' and ur['lower']==[0.] and ur['upper']==[1.]
 original=G.responses
 def refusal(*a,**kw):raise ArithmeticError('injected arithmetic refusal')
 try:
  G.responses=refusal;nr=G.solve(case)
 finally:G.responses=original
 assert nr['status']=='numerical_refusal' and nr['lower']==[0.] and nr['upper']==[1.]
 baseline=G.solve(case,wall_cap=2.,max_leaves=1);calls=[0]
 def child_stop(*a,**kw):
  calls[0]+=1
  if calls[0]==7:raise G.Deadline()
  return original(*a,**kw)
 try:
  G.responses=child_stop;inter=G.solve(case,wall_cap=2.,max_leaves=4)
 finally:G.responses=original
 assert calls[0]==7 and inter['stop_reason']=='time_cap' and inter['splits']==0 and inter['leaf_count']==1
 assert inter['lower']==baseline['lower'] and inter['upper']==baseline['upper']
 return dict(malformed='ValueError',incompatible=er['status'],initial_interruption=ur['status'],
             arithmetic_failure=nr['status'],second_child_interruption_parent_retained=True,
             scope='Exact-rational enclosures; injected failures exercise transactional control flow')

checked('derivative_identity_uniform_bound_diagnostics',derivatives)
checked('exact_no_op_source_and_projection_slack',exact_references)
checked('root_orientation_and_target_restricted_extrema',orientation_and_targets)
checked('calibrated_points_parent_intersections_failed_transaction',splitting)
checked('generic_states_and_interrupted_child_transaction',generic_states)
out=dict(status='pass' if all(c['status']=='pass' for c in CHECKS) else 'fail',checks=CHECKS,
         wall_seconds=time.perf_counter()-START,
         scope='Sampled derivative checks are diagnostics. The float64 methods are not certified. The exact rational calculations enclose the exact binary-rational input model.')
atomic(ROOT/'results/verification.json',out)
print(json.dumps(out,indent=2))
raise SystemExit(0 if out['status']=='pass' else 1)

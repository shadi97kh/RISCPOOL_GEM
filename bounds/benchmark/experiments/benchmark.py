"""Run three methods on the same calibrated feasible sets, one case at a time.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/benchmark.py

Every case of cases.json fixes a source box, a prior scale interval and a
calibration interval; the feasible set is the part of box times scale interval
whose calibration response lies in the calibration interval. The methods bound
the future responses of the requested targets over that set:

    A  the calibrated rectangle (source box times compatible scale interval),
       float64
    B  refinement of the rectangle by sub-boxes, one split at a time, float64
    C  natural interval branch-and-bound in exact rational arithmetic
       (generic_interval.py)

Jobs run in the order listed in benchmark_config.json, each under the
wall-clock limit per case and the sub-box limits given there. One record per
case and method is written to results/benchmark/<case>__<method>.json; records
that exist are skipped. Each record holds the final report, the sequence of
intermediate reports with their elapsed times, the time at which the largest
endpoint gap first met each tolerance, and the report available at each
runtime checkpoint. The endpoint gap is the distance from an outer endpoint to
the nearest feasible point found: a float64 diagnostic for A and B, a rigorous
bound for C.
"""
import time
from common import ROOT,read,atomic,refinement
from generic_interval import solve as generic
CFG=ROOT/'experiments/benchmark_config.json'
def stopgap(s):
 g=s.get('lower_endpoint_gap');h=s.get('upper_endpoint_gap')
 return max(g+h) if g is not None and h is not None and min(g+h)>=-1e-10 else None

def specialized(case,method,cfg):
 t=time.perf_counter();cpu=time.process_time();st=None;trajectory=[];reason='completed_rectangle';limit=cfg['per_instance_seconds']
 def deadline():
  if time.perf_counter()-t>=limit:raise refinement.BudgetStop('wall-clock limit per case')
 def snap():
  s=refinement.snapshot(st,len(st['leaves']));s['elapsed_seconds']=time.perf_counter()-t;s['maximum_gap']=stopgap(s);return s
 try:
  st=refinement.initialize(case['observation'],cfg['refinement_settings'],deadline);trajectory.append(snap())
  if method=='B':
   while st['status']=='interval' and len(st['leaves'])<cfg['specialized_max_leaves']:
    deadline();before=st['splits'];refinement.advance(case['observation'],st,len(st['leaves'])+1,cfg['refinement_settings'],deadline);trajectory.append(snap())
    if st['stop_reason']=='endpoint_tolerance' or st['splits']==before:break
   reason=st.get('stop_reason') or 'completed'
 except refinement.BudgetStop:reason='time_cap'
 if st is None:
  r={'status':'unresolved','lower':[0.]*len(case['targets']),'upper':[1.]*len(case['targets']),'maximum_gap':None,'leaf_count':0,'witnesses':[]}
 else:
  r=snap();r['witnesses']={'lower':st['wlow'],'upper':st['whigh']};r['leaf_enclosures']=st['leaves'];r['unresolved_transactions']=st['unresolved_transactions']
 r.update(method=method,wall_seconds=time.perf_counter()-t,cpu_seconds=time.process_time()-cpu,stop_reason=reason,trajectory=trajectory,gap_type='float64 outer-to-tolerance-checked-witness diagnostic',formal_outward_certificate=False)
 return r

def main():
 cfg=read(CFG);cases={r['id']:r for r in read(ROOT/'experiments/cases.json')};out=ROOT/'results/benchmark';out.mkdir(exist_ok=True)
 for caseid,method in cfg['ordered_jobs']:
  c=cases[caseid];dest=out/f'{caseid}__{method}.json'
  if dest.exists():continue
  r=generic(c,cfg['per_instance_seconds'],cfg['generic_max_leaves'],cfg['runtime_checkpoints']) if method=='C' else specialized(c,method,cfg)
  r.update(case_id=caseid,n=c['n'],regime=c['regime'],origin=c['origin'],targets=c['targets'],status_counts_unit='case-method paired evaluation; not independent sample')
  for tol in cfg['endpoint_tolerances']:
   hist=r['trajectory']+[dict(r,trajectory=[])]
   hits=[s.get('elapsed_seconds',s.get('wall_seconds')) for s in hist if s.get('maximum_gap') is not None and s['maximum_gap']<=tol and s.get('status')=='interval']
   r['time_to_'+str(tol)]={'seconds':min(hits) if hits else None,'event_observed':bool(hits),'censor_seconds':r['wall_seconds']}
  # The report at a runtime checkpoint is the last one completed at or before
  # that time, never the first one completed after it.
  r['fixed_runtime']={}
  hist=r['trajectory']+[dict(r,trajectory=[])]
  for t in cfg['runtime_checkpoints']:
   available=[s for s in hist if s.get('elapsed_seconds',s.get('wall_seconds',float('inf')))<=t]
   if not available:r['fixed_runtime'][str(t)]={'available':False,'maximum_gap':None};continue
   s=max(available,key=lambda a:a.get('elapsed_seconds',a.get('wall_seconds',0)))
   r['fixed_runtime'][str(t)]={'available':True,'maximum_gap':s.get('maximum_gap'),'lower':s.get('lower'),'upper':s.get('upper'),'state_seconds':s.get('elapsed_seconds',s.get('wall_seconds'))}
  atomic(dest,r);print(caseid,method,r['stop_reason'],r.get('maximum_gap'),flush=True)
if __name__=='__main__':main()

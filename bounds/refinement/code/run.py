"""Run the refinement on the saved observations.

Usage, from the repository root:

    python3 bounds/refinement/code/run.py {pilot,final} [--cpu-seconds S]

`pilot` runs the 60 observations of replicates 0 and 1, `final` the 600
observations of replicates 2 to 21 (the `phase` field of
inputs/observed.jsonl). For every sub-box budget in config.json, in increasing
order, and every observation, one record is written to
results/<phase>/records/<id>_b<budget>.json; the state of each observation is
kept in results/<phase>/states/ so that a larger budget continues from the
smaller one. Records that exist are skipped, so an interrupted run resumes.
With --cpu-seconds the run stops once this process has used that much CPU
time; records not reached are simply absent.
"""
import time,os,json,resource,traceback,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1]
import refinement as F
from riscpool import identification as I

def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(I.json_safe(v),allow_nan=False));os.replace(tmp,p)
def main():
 ap=argparse.ArgumentParser(description='Refine the calibrated rectangle on the saved observations.')
 ap.add_argument('phase',choices=['pilot','final'])
 ap.add_argument('--cpu-seconds',type=float,default=None,help='stop once this process has used this much CPU time (default: no limit)')
 a=ap.parse_args();cfg=json.loads((R/'config.json').read_text())
 out=R/'results'/a.phase;out.mkdir(parents=True,exist_ok=True);mp=out/'manifest.json'
 if not mp.exists():write(mp,dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),phase=a.phase))
 startwall=time.monotonic();new=0;interrupted=False
 def deadline():
  if a.cpu_seconds is not None and time.process_time()>=a.cpu_seconds:raise F.BudgetStop('CPU-time limit reached')
 rows=[json.loads(l) for l in (R/'inputs/observed.jsonl').read_text().splitlines() if json.loads(l)['phase']==a.phase]
 try:
  for budget in cfg['budgets']:
   for o in rows:
    slug=o['id'].replace(':','_');rp=out/'records'/f'{slug}_b{budget}.json';sp=out/'states'/f'{slug}.json'
    if rp.exists():continue
    deadline();t=time.process_time();w=time.monotonic()
    st=json.loads(sp.read_text()) if sp.exists() else None
    try:
     if st is None:st=F.initialize(o,cfg,deadline)
     F.advance(o,st,budget,cfg,deadline)
     rec=dict(id=o['id'],fixture=o['fixture'],replicate=o['replicate'],sigma=o['sigma'],factor=o['factor'],cal_target=o['cal_target'],targets=o['targets'],phase=a.phase,**F.snapshot(st,budget))
     rec.update(incremental_cpu_s=time.process_time()-t,incremental_wall_s=time.monotonic()-w,baseline_status=st['baseline_status'],witness_lower=st['wlow'],witness_upper=st['whigh'],leaf_enclosures=st['leaves'])
     st['cumulative_cpu_s']=st.get('cumulative_cpu_s',0.)+rec['incremental_cpu_s'];rec['cumulative_cpu_s']=st['cumulative_cpu_s']
     write(sp,st);write(rp,rec);new+=1
     if new%20==0:print(a.phase,'new',new,'budget',budget,'CPU',round(time.process_time(),1),flush=True)
    except F.BudgetStop:
     if st is not None:write(sp,st)
     raise
    except Exception as e:
     write(out/'failures'/f'{slug}_b{budget}.json',dict(error=repr(e),traceback=traceback.format_exc(),id=o['id'],budget=budget))
     if st is not None:write(sp,st)
     raise
 except F.BudgetStop as e:
  interrupted=True;print(str(e),flush=True)
 finally:
  entry=dict(phase=a.phase,cpu_s=time.process_time(),wall_s=time.monotonic()-startwall,new_records=new,capped=interrupted,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
  write(out/'completion.json',dict(planned_observations=len(rows),planned_budget_records=len(rows)*len(cfg['budgets']),completed_budget_records=len(list((out/'records').glob('*.json'))),new_records=new,capped=interrupted,invocation=entry))
  print(json.dumps(entry),flush=True)
if __name__=='__main__':main()

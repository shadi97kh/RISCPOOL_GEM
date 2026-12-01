"""Refinement of the calibrated rectangle with the box calculations on a GPU.

Usage, from the repository root (see backend.py for the two GPU variables):

    ONEPOOL_WORKER_SECONDS=<wall-clock limit> python3 bounds/refinement_gpu/code/worker.py {validate,pilot,final}

The splitting rule, the witnesses and the report are those of
bounds/refinement/code/refinement.py, whose functions are imported; the
settings (config.json) and observations (inputs/observed.jsonl) are those of
bounds/refinement. What differs is that the bounds on a box and the compatible
scale interval come from the kernels in backend.py, and that every observation
that can still be split is split once per round, so that all children of a
round go to the GPU in one batch.

validate  compares the GPU kernels with the CPU functions on the pilot
          observations, on sub-boxes taken from the CPU pilot records
          (bounds/refinement/results/pilot/records, written by
          bounds/refinement/code/run.py pilot) and on a few hand-made boxes,
          and writes results/validation.json.
pilot     60 observations (replicates 0 and 1).
final     600 observations (replicates 2 to 21).

pilot and final require a passing results/validation.json. They write one
record per observation and sub-box budget to results/<phase>/records/, the
state of each observation to results/<phase>/states/, and are resumable. CPU
and wall-clock time of a batch are divided equally among its observations.
Each invocation also writes its timing to logs/. The worker stops shortly
before ONEPOOL_WORKER_SECONDS have elapsed; without the variable it stops at
once.
"""
import os,time,sys,json,math,copy,traceback
from pathlib import Path
START=time.perf_counter();DEADLINE=START+float(os.environ.get('ONEPOOL_WORKER_SECONDS','0'))
R=Path(__file__).resolve().parents[1];CPU=R.parent/'refinement'
sys.path.insert(0,str(CPU/'code'));import refinement as F
from scipy.special import expit,logit
import numpy as np
from backend import Backend,torch
cfg=json.loads((CPU/'config.json').read_text())
WITNESS_CPU=0.
def witnesses(*args):
 global WITNESS_CPU
 t=time.process_time()
 try:return F.collect_witnesses(*args)
 finally:WITNESS_CPU+=time.process_time()-t
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(F.I.json_safe(v),allow_nan=False));os.replace(tmp,p)
def deadline():
 if time.perf_counter()>DEADLINE-4:raise F.BudgetStop('wall-clock limit reached')
def observations(phase):return [json.loads(l) for l in (CPU/'inputs/observed.jsonl').read_text().splitlines() if json.loads(l)['phase']==phase]
def sourcebox(o):
 ci=F.I.simultaneous_logit_intervals(o['z'],o['sigma'],cfg['alpha_source']);cc=F.I.simultaneous_logit_intervals([o['z_cal']],o['sigma'],cfg['alpha_calibration'])
 return dict(l=ci['lower'],u=ci['upper'],x=o['x'],xp=o['xp'],xcal=o['xcal'],a=o['a_bounds'],targets=o['targets'],cal_target=o['cal_target'],ci=[cc['lower'][0],cc['upper'][0]])
def validate(B):
 rows=observations('pilot');boxes=[sourcebox(o) for o in rows];start=time.perf_counter();gpu_cal=B.calibrate(boxes);cpu_cal=[F.R.calibration_scale_box(b['l'],b['u'],b['x'],b['xcal'],b['a'],b['cal_target'],b['ci']) for b in boxes];scale_diff=0
 for b,g,c in zip(boxes,gpu_cal,cpu_cal):
  assert g['status']==c['status'];assert g['status']=='interval';scale_diff=max(scale_diff,max(abs(np.log(np.array([g['lower'],g['upper']])/np.array([c['lower'],c['upper']])))));b['a']=[c['lower'],c['upper']]
 assert scale_diff<=1e-6
 # Compare on fixed boxes and scale intervals: the source boxes, and leaves taken from the CPU pilot records.
 fixed=copy.deepcopy(boxes)
 for o in rows[::6]:
  rec=json.loads((CPU/'results/pilot/records'/f"{o['id'].replace(':','_')}_b32.json").read_text())
  for leaf in rec['leaf_enclosures'][:4]:fixed.append(dict(sourcebox(o),l=leaf['l'],u=leaf['u'],a=leaf['a']))
 # Hand-made boxes: interior stationary points, degenerate (single-point) boxes, unchanged abundances, zero abundances and a root close to one.
 for p in [[1.,4.,.2],[1.,1.,1.],[0.,0.,0.],[1.00000001,1.,1.],[.1,7.,3.]]:
  for exact in [False,True]:fixed.append(dict(l=[.2,.3,.4],u=[.2,.3,.4] if exact else [.8,.7,.9],x=[1.,1.,1.],xp=p,a=[.01,20.],targets=[0,1,2]))
 gres=B.responses(fixed[:-10])+B.responses(fixed[-10:]);diff=0;phys=0;viol=0;endpoint_witness=0;maxroot=0
 for b,g in zip(fixed,gres):
  deadline();c=F.R._checked_box(np.array(b['l']),np.array(b['u']),np.array(b['x']),np.array(b['xp']),b['a'],[0,0],b['targets'],'sharp');assert g['status']=='interval'
  d=float(np.max(np.abs(np.array(F.bounds(g))-np.array(F.bounds(c)))));diff=max(diff,d);assert d<=1e-10,(b,d)
  for t,row in zip(b['targets'],g['diagnostics']['targets']):
   for side in ['lower','upper']:
    w=row[side+'_witness'];y,proof=F.physical(w['q'],w['a'],b['x'],b['xp']);phys=max(phys,proof['scaled_residual']);viol=max(viol,float(max(0,np.max(np.array(b['l'])-w['q']),np.max(np.array(w['q'])-b['u']))));endpoint_witness=max(endpoint_witness,abs(y[t]-g['targets'][b['targets'].index(t)][side]))
   maxroot=max(maxroot,*[d['scaled_residual'] for d in row['diagnostics']])
 assert phys<=1e-10 and viol<=1e-10 and endpoint_witness<3e-10
 # Single-point source box with incompatible and compatible calibration intervals; an invalid box must raise.
 b=copy.deepcopy(boxes[0]);b['l']=b['u']=[.5]*len(b['l']);b['ci']=[.6,.7];assert B.calibrate([b])[0]['status']=='empty'
 b['ci']=[.4,.6];assert B.calibrate([b])[0]['status']=='interval'
 bad=copy.deepcopy(b);bad['l']=[0.]*len(b['l'])
 try:B.responses([bad]);raise AssertionError('invalid input accepted')
 except ValueError:pass
 report=dict(status='PASS',pilot_calibration_boxes=len(boxes),fixed_response_boxes=len(fixed),max_response_endpoint_difference=diff,max_log_scale_endpoint_difference=scale_diff,max_independent_physical_residual=phys,max_witness_constraint_violation=viol,max_endpoint_witness_difference=endpoint_witness,max_gpu_root_residual=maxroot,checks=['fixed saved pilot source boxes','fixed inherited leaf boxes','interior stationary extrema','exact source','no-op roots and compatible calibration','incompatible calibration empty','invalid input remains error','zero future abundance','near-unit shift','physical endpoint witnesses'],wall_s=time.perf_counter()-start)
 write(R/'results/validation.json',report);print(json.dumps(report),flush=True)

def main():
 phase=sys.argv[1];B=Backend()
 try:
  if phase=='validate':validate(B)
  else:campaign(B,phase)
 finally:
  torch.cuda.synchronize();write(R/'logs'/f'{phase}_{time.time_ns()}.json',dict(phase=phase,wall_s=time.perf_counter()-START,kernel_event_s=B.kernel_s,transfer_wall_s=B.transfer_s,kernel_launches=B.calls,root_or_projection_queries=B.queries,peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(0),dtype='float64',independent_witness_cpu_s=WITNESS_CPU))

def initial_states(B,rows):
 boxes=[sourcebox(o) for o in rows];cals=B.calibrate(boxes);valid=[];ids=[];states=[]
 for idx,(o,b,cal) in enumerate(zip(rows,boxes,cals)):
  k=len(o['targets']);st=dict(status=cal['status'],baseline_lower=[0.]*k,baseline_upper=[1.]*k,baseline_status=cal['status'],leaves=[],wlow=[None]*k,whigh=[None]*k,witnesses_attempted=0,witnesses_accepted=0,witness_failures=0,splits=0,node_calculations=1,discarded_children=0,unresolved_transactions=0,raw_nesting_discrepancy_max=0.,next_id=1,no_op=bool(np.array_equal(o['x'],o['xcal'])),stop_reason=None,events=[],ci=b['ci'],original_l=b['l'],original_u=b['u'])
  states.append(st)
  if cal['status']=='interval':b['a']=[cal['lower'],cal['upper']];valid.append(b);ids.append(idx)
  elif cal['status']=='empty':st.update(baseline_lower=[None]*k,baseline_upper=[None]*k)
 for idx,res,b in zip(ids,B.responses(valid),valid):
  st=states[idx];st['baseline_status']=st['status']=res['status']
  if res['status']!='interval':continue
  st['baseline_lower'],st['baseline_upper']=F.bounds(res);leaf=F._leaf(0,b['l'],b['u'],b['a'],res);st['leaves']=[leaf];st['_res']=res
 noops=[];noids=[]
 for idx,(o,st) in enumerate(zip(rows,states)):
  if st['status']!='interval' or not st['no_op']:continue
  b=copy.deepcopy(boxes[idx]);t=o['cal_target'];l=b['l'][t];u=b['u'][t];b['l'][t]=max(l,st['ci'][0]);b['u'][t]=min(u,st['ci'][1]);st['no_op_contraction']=dict(source_coordinate=t,before=[l,u],after=[b['l'][t],b['u'][t]])
  if b['l'][t]>b['u'][t]:st.update(status='empty',leaves=[],stop_reason='no_op_incompatible');continue
  noops.append(b);noids.append(idx)
 for idx,b,res in zip(noids,noops,B.responses(noops)):
  st=states[idx]
  if res['status']!='interval':st['leaves'][0]['blocked']=True;st['unresolved_transactions']+=1;continue
  st['leaves']=[F._leaf(0,b['l'],b['u'],b['a'],res,st['leaves'][0],st,cfg)];st['_res']=res
 for o,st in zip(rows,states):
  if st['status']=='interval':witnesses(o,st,st['leaves'][0],st.pop('_res'),cfg,deadline)
 return states

def select_parent(o,st,budget):
 if st['status']!='interval' or len(st['leaves'])>=budget:return None
 gl,gu=F.gaps(st)
 if gl is not None and max(gl+gu)<=cfg['endpoint_gap_tolerance'] and min(gl+gu)>=-cfg['witness_constraint_tolerance']:st['stop_reason']='endpoint_tolerance';return None
 candidates=[l for l in st['leaves'] if not l['blocked']]
 if not candidates:st['stop_reason']='no_resolved_splittable_leaf';return None
 def priority(l):
  if any(w is None for w in st['wlow']+st['whigh']):v=max(np.asarray(l['upper'])-l['lower'])
  else:v=max(max(st['wlow'][j]['future_response'][j]-l['lower'][j],l['upper'][j]-st['whigh'][j]['future_response'][j]) for j in range(len(o['targets'])))
  return (-float(v),l['id'])
 parent=min(candidates,key=priority);l=np.asarray(parent['l']);u=np.asarray(parent['u']);den=logit(st['original_u'])-logit(st['original_l']);span=logit(u)-logit(l);weights=np.ones(len(l));weights[o['cal_target']]=4.;scores=np.divide(weights*span,den,out=np.zeros_like(span),where=den>0);j=int(np.argmax(scores));m=float(expit((logit(l[j])+logit(u[j]))/2))
 if not l[j]<m<u[j]:parent['blocked']=True;return select_parent(o,st,budget)
 ul=u.copy();ul[j]=m;ll=l.copy();ll[j]=m
 return parent,[(l.tolist(),ul.tolist()),(ll.tolist(),u.tolist())]

def batch_round(B,rows,states,budget):
 jobs=[];boxes=[];parents={}
 for idx,(o,st) in enumerate(zip(rows,states)):
  choice=select_parent(o,st,budget)
  if choice is None:continue
  parent,children=choice;parents[idx]=parent
  for l,u in children:boxes.append(dict(l=l,u=u,a=parent['a'],x=o['x'],xcal=o['xcal'],xp=o['xp'],targets=o['targets'],cal_target=o['cal_target'],ci=st['ci']));jobs.append(idx)
 if not boxes:return False
 deadline();cals=B.calibrate(boxes);resboxes=[];rids=[];results={}
 for j,(b,c) in enumerate(zip(boxes,cals)):
  if c['status']=='interval':b['a']=[max(b['a'][0],c['lower']),min(b['a'][1],c['upper'])];resboxes.append(b);rids.append(j)
  else:results[j]=c
 for j,res in zip(rids,B.responses(resboxes)):results[j]=res
 groups={idx:[] for idx in parents}
 for j,idx in enumerate(jobs):groups[idx].append((boxes[j],results[j]))
 for idx,pairs in groups.items():
  deadline();o=rows[idx];st=states[idx];parent=parents[idx];new=[];nr=[];empties=0
  try:
   for b,res in pairs:
    st['node_calculations']+=1
    if res['status']=='fallback':raise F.I.NumericalFailure('GPU child bracket/projection refusal')
    if res['status']=='empty':
     if F.has_witness_in_box(st,b['l'],b['u']):raise F.I.NumericalFailure('empty child contradicts physical witness')
     empties+=1;continue
    leaf=F._leaf(st['next_id']+len(new),b['l'],b['u'],b['a'],res,parent,st,cfg);new.append(leaf);nr.append(res)
  except F.I.NumericalFailure as e:parent['blocked']=True;st['unresolved_transactions']+=1;st['events'].append(dict(kind='child_transaction_unresolved',reason=str(e)));continue
  st['leaves'].remove(parent);st['leaves'].extend(new);st['next_id']+=len(new);st['splits']+=1;st['discarded_children']+=empties
  if not new and not st['leaves']:
   if any(w is not None for w in st['wlow']):raise RuntimeError('empty contradicts witness')
   st.update(status='empty',stop_reason='all_children_incompatible');continue
  for leaf,res in zip(new,nr):witnesses(o,st,leaf,res,cfg,deadline)
 return True

def campaign(B,phase):
 assert phase in ['pilot','final'];assert json.loads((R/'results/validation.json').read_text())['status']=='PASS'
 out=R/'results'/phase;rows=observations(phase);states=[];new=0;capped=False;start=time.perf_counter();cpu=time.process_time();witness_cpu0=time.process_time()
 manifest=out/'manifest.json'
 if not manifest.exists():write(manifest,dict(rows=len(rows),phase=phase,batching='one split per active observation; all children jointly projected',budget_order=cfg['budgets']))
 existing=[out/'states'/f"{o['id'].replace(':','_')}.json" for o in rows]
 try:
  if all(p.exists() for p in existing):states=[json.loads(p.read_text()) for p in existing]
  else:
   assert not any(p.exists() for p in existing),'partial initialization must be explicitly resolved';states=initial_states(B,rows)
  previous=time.perf_counter();prev_cpu=time.process_time()
  for budget in cfg['budgets']:
   if all((out/'records'/f"{o['id'].replace(':','_')}_b{budget}.json").exists() for o in rows):continue
   while batch_round(B,rows,states,budget):
    if time.perf_counter()-previous>30:
     for p,st in zip(existing,states):write(p,st)
     print(phase,'budget',budget,'leaf range',min(len(s['leaves']) for s in states),max(len(s['leaves']) for s in states),'wall',round(time.perf_counter()-start,1),flush=True);previous=time.perf_counter()
   # The wall-clock and CPU time of the batch are divided equally among the observations.
   elapsed=time.perf_counter()-start;cp=time.process_time()-cpu
   for o,st,p in zip(rows,states,existing):
    gl,gu=F.gaps(st)
    if st['status']=='interval':st['stop_reason']='endpoint_tolerance' if gl is not None and max(gl+gu)<=cfg['endpoint_gap_tolerance'] and min(gl+gu)>=-cfg['witness_constraint_tolerance'] else ('leaf_budget' if len(st['leaves'])>=budget else 'no_resolved_splittable_leaf')
    cumulative=cp/len(rows);inc=cumulative-st.get('cumulative_cpu_s',0);st['cumulative_cpu_s']=cumulative
    rec=dict(id=o['id'],fixture=o['fixture'],replicate=o['replicate'],sigma=o['sigma'],factor=o['factor'],cal_target=o['cal_target'],targets=o['targets'],phase=phase,**F.snapshot(st,budget))
    rec.update(incremental_cpu_s=inc,cumulative_cpu_s=cumulative,cumulative_amortized_wall_s=elapsed/len(rows),cost_scope='equally allocated batch cost, not individual latency',baseline_status=st['baseline_status'],witness_lower=st['wlow'],witness_upper=st['whigh'],leaf_enclosures=st['leaves'])
    write(p,st);rp=out/'records'/f"{o['id'].replace(':','_')}_b{budget}.json"
    if not rp.exists():write(rp,rec);new+=1
   print(phase,'completed budget',budget,'new records',new,'wall',round(elapsed,2),'kernel',round(B.kernel_s,2),flush=True)
 except F.BudgetStop:
  capped=True;print('Wall-clock limit reached; states are saved, budgets not finished have no records',flush=True)
 finally:
  for p,st in zip(existing,states):write(p,st)
  write(out/'completion.json',dict(planned_budget_records=len(rows)*4,completed_budget_records=len(list((out/'records').glob('*.json'))),new_records=new,capped=capped,wall_s=time.perf_counter()-start,supporting_cpu_s=time.process_time()-cpu))

if __name__=='__main__':main()


"""Summarize the saved refinement records. No bounds are recomputed.

Usage, from the repository root:

    python3 bounds/refinement/code/analyze.py

Reads results/final/records/*.json and inputs/evaluation_only.json and writes,
in results/summary/:

    per_observation.csv   one row per observation and sub-box budget
    per_target.csv        one row per observation, budget and target
    conditions.csv        one row per noise level, calibration factor and budget
    fixtures.csv          the same, split by fixture
    planned_completed.csv number of records planned and present per condition
    budget_matched.csv    conditions.csv restricted to the observations that
                          are present at every budget
    checks.json           record counts and the consistency checks made here

and the figure figures/refinement.{pdf,svg,png}.

"baseline" is the calibrated rectangle and "refined" the union over sub-boxes.
Widths are means over the three targets. An empty report counts as width zero
and as not covering. A threshold decision is "above" when the lower endpoint
minus the guard is at least the threshold, "below" when the upper endpoint plus
the guard is under it, and otherwise undetermined.
"""
import csv,json,math
from pathlib import Path
import numpy as np
from scipy.stats import norm,t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];cfg=json.loads((R/'config.json').read_text());OUT=R/'results/summary';OUT.mkdir(exist_ok=True)

def writecsv(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def wilson(k,n):
 z=norm.ppf(.975);d=1+z*z/n;p=k/n
 return [(p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d,(p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d]
def metric(status,lo,hi,y):
 if status=='empty':return dict(width=0.,width_nonempty=None,joint_covered=False,abstention=1.,false_decisions=0,made_decisions=0,decision_count=len(y)*len(cfg['thresholds']))
 lo=np.array(lo);hi=np.array(hi);y=np.array(y);guard=cfg['decision_guard']
 dec=[('above' if l-guard>=th else 'below' if u+guard<th else 'undetermined',yy,th) for l,u,yy in zip(lo,hi,y) for th in cfg['thresholds']]
 return dict(width=float(np.mean(hi-lo)),width_nonempty=float(np.mean(hi-lo)),joint_covered=bool(np.all((lo-cfg['coverage_tolerance']<=y)&(y<=hi+cfg['coverage_tolerance']))),
  abstention=sum(d[0]=='undetermined' for d in dec)/len(dec),false_decisions=sum((d=='above' and yy<th) or (d=='below' and yy>=th) for d,yy,th in dec),made_decisions=sum(d[0]!='undetermined' for d in dec),decision_count=len(dec))
def mean(rows,key):
 v=[r[key] for r in rows if r.get(key) is not None];return float(np.mean(v)) if v else None

def summarize(rows):
 base=mean(rows,'baseline_width');out=mean(rows,'refined_width');inner=mean(rows,'inner_width');gaps=[r for r in rows if r['gap_lower'] is not None]
 return dict(n=len(rows),baseline_mean_width=base,refined_mean_width=out,paired_mean_tightening=base-out,
  ratio_mean_width_reduction_percent=100*(base-out)/base if base else None,
  refined_nonempty_mean_width=mean(rows,'refined_width_nonempty'),baseline_nonempty_mean_width=mean(rows,'baseline_width_nonempty'),
  mean_lower_endpoint_gap=mean(rows,'gap_lower'),mean_upper_endpoint_gap=mean(rows,'gap_upper'),max_endpoint_gap=max([r['gap_max'] for r in gaps],default=None),
  witness_resolved_observations=len(gaps),missing_witness_observations=sum(r['refined_status']!='empty' and r['gap_lower'] is None for r in rows),
  tolerance_closed_observations=sum(r['gap_max'] is not None and r['gap_max']<=cfg['endpoint_gap_tolerance'] for r in rows),
  exact_loss_lower=base-out,exact_loss_upper=base-inner if len(gaps)==len(rows) else None,
  baseline_joint_covered=sum(r['baseline_joint_covered'] for r in rows),refined_joint_covered=sum(r['refined_joint_covered'] for r in rows),
  baseline_abstention=mean(rows,'baseline_abstention'),refined_abstention=mean(rows,'refined_abstention'),
  baseline_false_decisions=sum(r['baseline_false_decisions'] for r in rows),refined_false_decisions=sum(r['refined_false_decisions'] for r in rows),decision_count=sum(r['decision_count'] for r in rows),baseline_made_decisions=sum(r['baseline_made_decisions'] for r in rows),refined_made_decisions=sum(r['refined_made_decisions'] for r in rows),
  baseline_empty=sum(r['baseline_status']=='empty' for r in rows),refined_empty=sum(r['refined_status']=='empty' for r in rows),
  baseline_fallback=sum(r['baseline_status']=='fallback' for r in rows),refined_fallback=sum(r['refined_status']=='fallback' for r in rows),
  mean_cumulative_cpu_s=mean(rows,'cumulative_cpu_s'),sum_incremental_cpu_s=sum(r['incremental_cpu_s'] for r in rows),mean_leaf_count=mean(rows,'leaf_count'),
  unresolved_transactions=sum(r['unresolved_transactions'] for r in rows),witness_failures=sum(r['witness_failures'] for r in rows),witnesses_attempted=sum(r['witnesses_attempted'] for r in rows),witnesses_accepted=sum(r['witnesses_accepted'] for r in rows),discarded_children=sum(r['discarded_children'] for r in rows),blocked_leaves=sum(r['blocked_leaves'] for r in rows),mean_node_calculations=mean(rows,'node_calculations'),raw_nesting_discrepancy_max=max(r['raw_nesting_discrepancy_max'] for r in rows))

def main():
 evals=json.loads((R/'inputs/evaluation_only.json').read_text());observations=[];targets=[];raw={};baseline_error=0.;violations=[]
 for p in sorted((R/'results/final/records').glob('*.json')):
  r=json.loads(p.read_text());v=evals[r['id']];y=v['truth'];bs=r['baseline_status'];bm=metric(bs,r['baseline_lower'],r['baseline_upper'],y);fm=metric(r['status'],r['lower'],r['upper'],y)
  old=v['saved_baseline'];assert old['status']==bs
  if bs!='empty':baseline_error=max(baseline_error,float(np.max(np.abs(np.r_[np.asarray(r['baseline_lower'])-old['lower'],np.asarray(r['baseline_upper'])-old['upper']]))))
  assert baseline_error<1e-8,baseline_error
  row={k:r[k] for k in ['id','fixture','replicate','sigma','factor','budget','leaf_count','cumulative_cpu_s','incremental_cpu_s','unresolved_transactions','raw_nesting_discrepancy_max','stop_reason','splits','node_calculations','discarded_children','blocked_leaves','witnesses_attempted','witnesses_accepted','witness_failures']}
  row.update(baseline_status=bs,refined_status=r['status'],**{'baseline_'+k:v for k,v in bm.items()},**{'refined_'+k:v for k,v in fm.items()},decision_count=fm['decision_count'])
  gl=r['lower_endpoint_gap'];gu=r['upper_endpoint_gap']
  if gl is not None:assert min(gl+gu)>=-cfg['witness_constraint_tolerance'],(r['id'],gl,gu)
  row.update(gap_lower=None if gl is None else float(np.mean(gl)),gap_upper=None if gu is None else float(np.mean(gu)),gap_max=None if gl is None else float(max(gl+gu)),inner_width=None if r['inner_width'] is None else float(np.mean(r['inner_width'])))
  row['paired_tightening']=bm['width']-fm['width'];observations.append(row);raw[(r['id'],r['budget'])]=r
  if row['paired_tightening']<-1e-10:violations.append(dict(id=r['id'],budget=r['budget'],kind='negative_tightening',value=row['paired_tightening']))
  for j,tid in enumerate(r['targets']):
   targets.append({k:row[k] for k in ['id','fixture','replicate','sigma','factor','budget']}|dict(target=tid,truth=y[j],baseline_lower=None if r['baseline_lower'] is None else r['baseline_lower'][j],baseline_upper=None if r['baseline_upper'] is None else r['baseline_upper'][j],refined_lower=None if r['lower'] is None else r['lower'][j],refined_upper=None if r['upper'] is None else r['upper'][j],lower_gap=None if gl is None else gl[j],upper_gap=None if gu is None else gu[j],inner_width=None if gl is None else r['inner_width'][j]))
 for (ident,budget),r in raw.items():
  prior=[b for b in cfg['budgets'] if b<budget and (ident,b) in raw]
  if not prior or r['status']=='empty':continue
  old=raw[(ident,max(prior))]
  err=max(0.,max(np.asarray(old['lower'])-r['lower']),max(np.asarray(r['upper'])-old['upper']))
  if err>1e-10:violations.append(dict(id=ident,budget=budget,kind='budget_nesting',value=float(err)))
 assert not violations,violations
 writecsv('per_observation.csv',observations);writecsv('per_target.csv',targets)
 summaries=[];fixtures=[];planned=[]
 for sigma in cfg['sigmas']:
  for factor in cfg['factors']:
   for budget in cfg['budgets']:
    rows=[r for r in observations if (r['sigma'],r['factor'],r['budget'])==(sigma,factor,budget)]
    planned.append(dict(sigma=sigma,factor=factor,budget=budget,planned=100,completed=len(rows),not_run=100-len(rows)))
    if not rows:continue
    fs=[]
    for fi in cfg['fixtures']:
     rr=[r for r in rows if r['fixture']==fi]
     if not rr:continue
     d=dict(sigma=sigma,factor=factor,budget=budget,fixture=fi,**summarize(rr));d['coverage_wilson_low'],d['coverage_wilson_high']=wilson(d['refined_joint_covered'],d['n']);fixtures.append(d);fs.append(d)
    s=dict(sigma=sigma,factor=factor,budget=budget,**summarize(rows));s['fixture_count']=len(fs);s['complete_balanced_condition']=len(rows)==100
    gain=[d['paired_mean_tightening'] for d in fs];s['paired_gain_fixture_sd']=float(np.std(gain,ddof=1)) if len(gain)>1 else None
    if len(fs)==5:
     m=float(np.mean(gain));half=float(t.ppf(.975,4)*np.std(gain,ddof=1)/np.sqrt(5));s['paired_gain_descriptive_t_low']=m-half;s['paired_gain_descriptive_t_high']=m+half
    summaries.append(s)
 writecsv('conditions.csv',summaries);writecsv('fixtures.csv',fixtures);writecsv('planned_completed.csv',planned)
 info=dict(completed_observations=len({r['id'] for r in observations}),completed_budget_records=len(observations),planned_budget_records=2400,not_run_budget_records=2400-len(observations),baseline_saved_endpoint_max_difference=baseline_error,nesting_violations=violations,phase='final_only',no_new_noise_or_systems=True)
 (OUT/'checks.json').write_text(json.dumps(info,indent=2))
 matched=[]
 for sigma in cfg['sigmas']:
  for factor in cfg['factors']:
   sets=[{r['id'] for r in observations if (r['sigma'],r['factor'],r['budget'])==(sigma,factor,b)} for b in cfg['budgets']]
   common=set.intersection(*sets) if all(sets) else set()
   for budget in cfg['budgets']:
    rr=[r for r in observations if r['id'] in common and r['budget']==budget]
    if rr:matched.append(dict(sigma=sigma,factor=factor,budget=budget,**summarize(rr)))
 writecsv('budget_matched.csv',matched)
 if matched:plot(matched)
 print(json.dumps(info,indent=2))

def plot(rows):
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
 fig,axs=plt.subplots(1,3,figsize=(8.2,4.3));colors=plt.cm.viridis(np.linspace(.05,.90,6));conds=[(s,f) for s in cfg['sigmas'] for f in cfg['factors']]
 for idx,((sig,fac),color) in enumerate(zip(conds,colors)):
  rr=sorted([r for r in rows if r['sigma']==sig and r['factor']==fac],key=lambda r:r['budget'])
  if not rr:continue
  xs=[r['budget'] for r in rr];label=f'{chr(65+idx)}: SD {sig:g}, factor {fac:g} (n={rr[0]["n"]})'
  axs[0].plot(xs,[r['ratio_mean_width_reduction_percent'] for r in rr],marker='o',ms=3,color=color,label=label)
  axs[2].plot(xs,[r['mean_cumulative_cpu_s'] for r in rr],marker='o',ms=3,color=color)
  r=rr[-1];lower=r['exact_loss_lower'];upper=r['exact_loss_upper']
  axs[1].bar(idx,lower,color=color,width=.7)
  if upper is not None:axs[1].errorbar(idx,lower,yerr=[[0.],[max(0.,upper-lower)]],fmt='none',color='#263745',capsize=3)
  else:axs[1].text(idx,lower,'?',ha='center',va='bottom')
 axs[0].set(title='Achieved tightening',xlabel='Leaf budget',ylabel='Mean width reduction (%)')
 axs[1].set(title='Relaxation-loss bracket',ylabel='Fractional-response width',xticks=np.arange(6),xticklabels=list('ABCDEF'),xlabel='Condition; budget 128')
 axs[2].set(title='Computational cost',xlabel='Leaf budget',ylabel='Mean cumulative CPU seconds')
 for ax in [axs[0],axs[2]]:ax.set_xscale('log',base=2);ax.set_xticks(cfg['budgets'],[str(b) for b in cfg['budgets']]);ax.grid(alpha=.2)
 axs[2].set_yscale('log');axs[1].grid(axis='y',alpha=.2)
 handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.02),frameon=False)
 fig.subplots_adjust(bottom=.32,wspace=.64,top=.88)
 (R/'figures').mkdir(exist_ok=True)
 for ext in ['pdf','svg','png']:fig.savefig(R/'figures'/('refinement.'+ext),dpi=220,bbox_inches='tight')
 plt.close(fig)

if __name__=='__main__':main()

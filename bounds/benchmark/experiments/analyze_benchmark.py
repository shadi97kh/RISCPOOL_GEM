"""Summarize the saved benchmark records. No bounds are recomputed.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/analyze_benchmark.py

Reads the 48 records results/benchmark/<case>__<method>.json listed in
benchmark_config.json and writes

    results/benchmark_summary.json    per method: cases meeting the endpoint-gap
                                      tolerances 1e-3 and 1e-4, stops at the
                                      time and sub-box limits, mean time, median
                                      gap and mean width; and two consistency
                                      checks across methods
    results/benchmark_summary.csv     the per-method part as a table
    results/benchmark_all_cases.csv   one row per case and method
    figures/matched_benchmark.{pdf,svg,png}

The consistency checks are that the refined interval (B) is nested in the
rectangle interval (A), and that no float64 interval (A or B) excludes the
response enclosure of a feasible point certified by the exact method (C). The
script exits with an error if either fails.
"""
import json,csv,statistics
from fractions import Fraction
from common import ROOT,read,atomic
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
cfg=read(ROOT/'experiments/benchmark_config.json');rows=[read(ROOT/'results/benchmark'/f'{cid}__{m}.json') for cid,m in cfg['ordered_jobs']]
assert len(rows)==48
summ=[]
for method in ['A','B','C']:
 rs=[r for r in rows if r['method']==method];g=[r['maximum_gap'] for r in rs if r['maximum_gap'] is not None]
 summ.append({'method':method,'cases':len(rs),'primary_solved':sum(r['time_to_0.001']['event_observed'] for r in rs),'strict_solved':sum(r['time_to_0.0001']['event_observed'] for r in rs),'time_caps':sum(r['stop_reason']=='time_cap' for r in rs),'leaf_caps':sum(r['stop_reason']=='leaf_budget' for r in rs),'empty':sum(r['status']=='empty' for r in rs),'refusals':sum('refusal' in r['status'] or 'refusal' in r['stop_reason'] for r in rs),'missing_gap':len(rs)-len(g),'mean_wall_seconds':statistics.mean(r['wall_seconds'] for r in rs),'median_maximum_gap':statistics.median(g) if g else None,'mean_width':statistics.mean(statistics.mean(b-a for a,b in zip(r['lower'],r['upper'])) for r in rs if r['lower'] is not None),'gap_type':rs[0]['gap_type'],'mean_CPU_seconds':statistics.mean(r['cpu_seconds'] for r in rs)})
byid={r['case_id']:{m:next(s for s in rows if s['case_id']==r['case_id'] and s['method']==m) for m in ['A','B','C']} for r in rows}
violations=[];nesting=[]
for cid,d in byid.items():
 A,B,C=[d[m] for m in ['A','B','C']]
 if any(x<y-1e-8 for x,y in zip(B['lower'],A['lower'])) or any(x>y+1e-8 for x,y in zip(B['upper'],A['upper'])):nesting.append(cid)
 for w in C['witnesses']:
  for m in ['A','B']:
   for j in range(len(C['targets'])):
    if Fraction(d[m]['lower'][j])>Fraction(w['upper'][j]) or Fraction(d[m]['upper'][j])<Fraction(w['lower'][j]):violations.append([cid,m,j])
atomic(ROOT/'results/benchmark_summary.json',{'methods':summ,'paired_cases':16,'case_method_records':48,'sampling_uncertainty':'none asserted; descriptive paired fixed cases','specialized_nesting_violations':nesting,'certified_generic_witness_exclusions_by_float_methods':violations,'all_unfavorable_outcomes_retained':True,'max_case_wall_seconds':max(r['wall_seconds'] for r in rows)})
with (ROOT/'results/benchmark_summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summ[0]));w.writeheader();w.writerows(summ)
fields=['case_id','n','regime','method','status','stop_reason','wall_seconds','cpu_seconds','maximum_gap','leaf_count','gap_type']
with (ROOT/'results/benchmark_all_cases.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in rows)
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),gridspec_kw={'width_ratios':[1.6,1]});fig.subplots_adjust(left=.075,right=.985,bottom=.24,top=.85,wspace=.36)
colors={'A':'#808a94','B':'#227d91','C':'#b66739'};labels={'A':'Rectangle (float64)','B':'Refinement (float64)','C':'Generic (exact rational)'}
for m,offset in zip(['A','B','C'],[-.20,0,.20]):
 for i,r in enumerate([a for a in rows if a['method']==m]):
  point=r['fixed_runtime']['2.0'];v=point['maximum_gap'];x=[2,3,5,10].index(r['n'])+offset+(.045 if r['case_id'].endswith('_1') or '_1_' in r['case_id'] else -.045)
  if v is not None:axes[0].scatter(x,max(v,1e-7),color=colors[m],marker='o' if r['regime']=='informative' else '^',s=19,alpha=.8)
 axes[0].plot([],[],color=colors[m],marker='o',ls='',label=labels[m])
axes[0].axhline(.001,color='#555555',ls='--',lw=.8)
axes[0].set(yscale='log',xticks=range(4),xticklabels=['2','3','5','10'],xlabel='Target count (two systems per condition)',ylabel='Maximum endpoint gap at 2 s',title='(a) Same calibrated feasible set')
axes[0].legend(frameon=False,fontsize=7,loc='upper left')
for k,tol in enumerate([.001,.0001]):
 values=[s['primary_solved' if k==0 else 'strict_solved'] for s in summ]
 bars=axes[1].bar(np.arange(3)+(-.17 if k==0 else .17),values,width=.3,color='#227d91' if k==0 else '#a9c7cb',label=r'$10^{-3}$' if k==0 else r'$10^{-4}$')
 for bar,val in zip(bars,values):axes[1].text(bar.get_x()+bar.get_width()/2,val+.25,str(val),ha='center',fontsize=8)
axes[1].set(xticks=range(3),xticklabels=['Rectangle','Refinement','Generic'],ylim=(0,17),yticks=[0,4,8,12,16],ylabel='Cases meeting tolerance / 16',title='(b) Within the work limits')
axes[1].legend(frameon=False,fontsize=8,title='Maximum endpoint gap',title_fontsize=7)
fig.text(.08,.03,'Circles: informative; triangles: weak/high noise. Gaps are numerical, not sampling intervals.',fontsize=7.5)
(ROOT/'figures').mkdir(exist_ok=True)
for ext in ['pdf','svg','png']:fig.savefig(ROOT/'figures'/f'matched_benchmark.{ext}',dpi=350,bbox_inches='tight',pad_inches=.03)
plt.close(fig)
print(json.dumps(summ,indent=2));assert not nesting and not violations

"""Summarize the saved CPU and GPU refinement records side by side.

Usage, from the repository root:

    python3 bounds/refinement_gpu/code/summarize.py

Reads the records of both runs (bounds/refinement/results/final/records and
bounds/refinement_gpu/results/final/records), the simulated truth
(bounds/refinement/inputs/evaluation_only.json) and, for the source-only
interval widths, the raw output of the calibration panel
(bounds/panel/results/A_full/replicates.jsonl). No bounds are recomputed and
no GPU is needed. It writes, in results/summary/:

    per_observation.csv   one row per backend, observation and sub-box budget
    per_target.csv        one row per backend, observation, budget and target
    conditions.csv        one row per backend, noise level, calibration factor
                          and budget
    fixtures.csv          the same, split by fixture
    planned_completed.csv number of records planned and present per condition

and the figure figures/dependence.{pdf,svg,png}; a table of the conditions at
32 sub-boxes (CPU) and 128 sub-boxes (GPU) is printed.

The two backends are evaluated on the same observations and are reported in
separate rows, never pooled. "rect" is the calibrated rectangle, "out" the
refined interval, "full_source" the source-only interval at the full error
budget and "split_source" the source-only interval at the split budget.
"""
import json,csv,math
from pathlib import Path
import numpy as np
from scipy.stats import t,norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];CPU=R.parent/'refinement';OUT=R/'results/summary';OUT.mkdir(exist_ok=True)
source={r['id']:r['values'] for r in map(json.loads,(R.parent/'panel/results/A_full/replicates.jsonl').read_text().splitlines())}
evals=json.loads((CPU/'inputs/evaluation_only.json').read_text())
def csvwrite(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def wilson(k,n):
 z=norm.ppf(.975);p=k/n;d=1+z*z/n;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n));return (p+z*z/(2*n)-h)/d,(p+z*z/(2*n)+h)/d
rows=[];targetrows=[]
for backend,root in [('CPU',CPU),('GPU',R)]:
 for p in sorted((root/'results/final/records').glob('*.json')):
  r=json.loads(p.read_text());j=r['targets'].index(r['cal_target']);other=[k for k in range(3) if k!=j];rect=np.array(r['baseline_upper'])-r['baseline_lower'];out=np.array(r['upper'])-r['lower'];inner=np.array(r['inner_width']);gain=rect-out;s=source[r['id']];full=next(m for m in s['methods'] if m['method']=='no_calibration');split=next(m for m in s['methods'] if m['method']=='source_split_budget');truth=np.array(evals[r['id']]['truth']);covered=np.all(truth>=np.array(r['lower'])-1e-8) and np.all(truth<=np.array(r['upper'])+1e-8)
  dec=[('above' if l-1e-9>=th else 'below' if u+1e-9<th else 'abstain',y,th) for l,u,y in zip(r['lower'],r['upper'],truth) for th in [.25,.5,.75]]
  rows.append(dict(backend=backend,id=r['id'],fixture=r['fixture'],replicate=r['replicate'],sigma=r['sigma'],factor=r['factor'],budget=r['budget'],rect_width=float(rect.mean()),out_width=float(out.mean()),inner_width=float(inner.mean()),full_source_width=full['width'],split_source_width=split['width'],cal_gain=float(gain[j]),all_gain_sum=float(gain.sum()),other_rect=float(rect[other].mean()),other_out=float(out[other].mean()),lower_gap=float(np.mean(r['lower_endpoint_gap'])),upper_gap=float(np.mean(r['upper_endpoint_gap'])),max_gap=max(r['lower_endpoint_gap']+r['upper_endpoint_gap']),covered=int(covered),abstentions=sum(d=='abstain' for d,y,th in dec),false_decisions=sum((d=='above' and y<th) or (d=='below' and y>=th) for d,y,th in dec),leaf_count=r['leaf_count'],cumulative_cpu_s=r['cumulative_cpu_s'],incremental_cpu_s=r['incremental_cpu_s'],cumulative_amortized_wall_s=r.get('cumulative_amortized_wall_s'),incremental_wall_s=r.get('incremental_wall_s'),empty=int(r['status']=='empty'),fallback=int(r['status']=='fallback')))
  for k,target in enumerate(r['targets']):targetrows.append(dict(backend=backend,id=r['id'],fixture=r['fixture'],replicate=r['replicate'],sigma=r['sigma'],factor=r['factor'],budget=r['budget'],target=target,calibration_target=target==r['cal_target'],rect_width=rect[k],out_width=out[k],gain=gain[k],lower_gap=r['lower_endpoint_gap'][k],upper_gap=r['upper_endpoint_gap'][k]))
summary=[];fixtures=[]
def aggregate(rr):
 mean=lambda key:float(np.mean([r[key] for r in rr]));rect=mean('rect_width');out=mean('out_width');full=mean('full_source_width');og=mean('other_rect');oo=mean('other_out');g=mean('all_gain_sum');covered=sum(r['covered'] for r in rr);wl,wu=wilson(covered,len(rr))
 return dict(n=len(rr),rect_width=rect,out_width=out,full_source_width=full,split_source_width=mean('split_source_width'),gain_percent=100*(rect-out)/rect,vs_full_source_percent=100*(out-full)/full,calibration_target_share_percent=100*mean('cal_gain')/g if g else None,other_target_reduction_percent=100*(og-oo)/og,loss_lower=rect-out,loss_upper=rect-mean('inner_width'),remaining_gap=mean('lower_gap')+mean('upper_gap'),max_endpoint_gap=max(r['max_gap'] for r in rr),closed=sum(r['max_gap']<=1e-4 for r in rr),covered=covered,coverage_wilson_low=wl,coverage_wilson_high=wu,abstention=sum(r['abstentions'] for r in rr)/(len(rr)*9),false_decisions=sum(r['false_decisions'] for r in rr),mean_leaf_count=mean('leaf_count'),cpu_s_amortized=mean('cumulative_cpu_s'),empty=sum(r['empty'] for r in rr),fallback=sum(r['fallback'] for r in rr))
for be in ['CPU','GPU']:
 for sig in [.05,.2]:
  for factor in [1,1.25,3]:
   for budget in [1,8,32,128]:
    rr=[r for r in rows if (r['backend'],r['sigma'],r['factor'],r['budget'])==(be,sig,factor,budget)]
    if not rr:continue
    info=dict(backend=be,sigma=sig,factor=factor,budget=budget);v=aggregate(rr);ff=[]
    for fi in range(5):
     subset=[r for r in rr if r['fixture']==fi]
     if subset:val=aggregate(subset);fixtures.append(dict(info,fixture=fi,**val));ff.append(val)
    gains=[q['loss_lower'] for q in ff];half=float(t.ppf(.975,len(ff)-1)*np.std(gains,ddof=1)/math.sqrt(len(ff)));v.update(descriptive_fixture_t_low=float(np.mean(gains))-half,descriptive_fixture_t_high=float(np.mean(gains))+half,balanced=len(rr)==100);summary.append(dict(info,**v))
csvwrite('per_observation.csv',rows);csvwrite('per_target.csv',targetrows);csvwrite('conditions.csv',summary);csvwrite('fixtures.csv',fixtures)
planned=[dict(backend=be,sigma=s,factor=f,budget=b,planned=100,completed=sum(r['backend']==be and r['sigma']==s and r['factor']==f and r['budget']==b for r in rows)) for be in ['CPU','GPU'] for s in [.05,.2] for f in [1,1.25,3] for b in [1,8,32,128]]
for p in planned:p['not_run']=p['planned']-p['completed']
csvwrite('planned_completed.csv',planned)
selected=[r for r in summary if (r['backend']=='CPU' and r['budget']==32) or (r['backend']=='GPU' and r['budget']==128)]
lines=['Percentages are ratios of mean widths; CPU and GPU rows are separate runs on the same observations. Full source-only uses alpha .05, calibration splits .025/.025.','','| Backend/budget | SD | Factor | n | Rect. | Refined | Full source | Gain % | vs full source % | Cal. share % | Other gain % | Remaining gap |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in selected:lines.append(f"| {r['backend']}/{r['budget']} | {r['sigma']} | {r['factor']} | {r['n']} | {r['rect_width']:.6f} | {r['out_width']:.6f} | {r['full_source_width']:.6f} | {r['gain_percent']:.3f} | {r['vs_full_source_percent']:+.3f} | {r['calibration_target_share_percent']:.2f} | {r['other_target_reduction_percent']:.3f} | {r['remaining_gap']:.6f} |")
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,3,figsize=(8.1,2.6));colors=plt.cm.viridis(np.linspace(.05,.9,6))
for i,((sig,fac),c) in enumerate(zip([(s,f) for s in [.05,.2] for f in [1,1.25,3]],colors)):
 rr=sorted([r for r in summary if r['backend']=='GPU' and r['sigma']==sig and r['factor']==fac],key=lambda r:r['budget']);cpu=next(r for r in summary if r['backend']=='CPU' and r['budget']==32 and r['sigma']==sig and r['factor']==fac)
 if not rr:continue
 axs[0].plot([r['budget'] for r in rr],[r['gain_percent'] for r in rr],color=c,marker='o',ms=3,label=f'{chr(65+i)}: {sig:g}, {fac:g}')
 axs[1].bar(i,cpu['calibration_target_share_percent'],color=c);last=rr[-1];axs[2].bar(i,last['loss_lower'],color=c);axs[2].errorbar(i,last['loss_lower'],yerr=[[0],[last['remaining_gap']]],fmt='none',color='#263745',capsize=3)
axs[0].set(title='GPU dependence refinement',xlabel='Leaf budget',ylabel='Mean width reduction (%)',xscale='log');axs[0].set_xticks([1,8,32,128],['1','8','32','128'])
axs[1].set(title='Calibration-target share',ylabel='Share of total tightening (%)',xticks=range(6),xticklabels=list('ABCDEF'),ylim=(0,105),xlabel='CPU32; post hoc descriptive')
axs[2].set(title='Unresolved precision',ylabel='Relaxation-loss bracket',xticks=range(6),xticklabels=list('ABCDEF'),xlabel='GPU128; outer / witness')
fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.08),frameon=False,title='Condition: source SD, broad multiplier')
fig.subplots_adjust(bottom=.35,wspace=.55,top=.87)
(R/'figures').mkdir(exist_ok=True)
for ext in ['pdf','svg','png']:fig.savefig(R/'figures'/f'dependence.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
print('\n'.join(lines))

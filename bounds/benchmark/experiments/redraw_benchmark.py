#!/usr/bin/env python3
"""Draw the benchmark figure from the saved records and summary.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/redraw_benchmark.py

Reads results/benchmark/*.json and results/benchmark_summary.json and writes
bounds/benchmark/figures/matched_benchmark.{pdf,svg,png}. Nothing is recomputed.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'experiments/benchmark_config.json').read_text())
rows=[json.loads((ROOT/'results/benchmark'/f'{cid}__{method}.json').read_text()) for cid,method in cfg['ordered_jobs']]
summ=json.loads((ROOT/'results/benchmark_summary.json').read_text())['methods']
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),gridspec_kw={'width_ratios':[1.6,1]});fig.subplots_adjust(left=.075,right=.985,bottom=.24,top=.76,wspace=.36)
colors={'A':'#808a94','B':'#227d91','C':'#b66739'};labels={'A':'Rectangle (float64)','B':'Refinement (float64)','C':'Generic (exact rational)'}
for m,offset in zip(['A','B','C'],[-.20,0,.20]):
 for i,r in enumerate([a for a in rows if a['method']==m]):
  point=r['fixed_runtime']['2.0'];v=point['maximum_gap'];x=[2,3,5,10].index(r['n'])+offset+(.045 if r['case_id'].endswith('_1') or '_1_' in r['case_id'] else -.045)
  if v is not None:axes[0].scatter(x,max(v,1e-7),color=colors[m],marker='o' if r['regime']=='informative' else '^',s=19,alpha=.8)
 axes[0].plot([],[],color=colors[m],marker='o',ls='',label=labels[m])
axes[0].axhline(.001,color='#555555',ls='--',lw=.8)
axes[0].set(yscale='log',xticks=range(4),xticklabels=['2','3','5','10'],xlabel='Target count (two systems per condition)',ylabel='Maximum endpoint gap at 2 s',title='(a) Same calibrated feasible set')
fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.53,1.01))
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

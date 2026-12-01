"""Draw the figures of the panel studies from saved summaries; nothing is solved or fitted.

    python3 bounds/plot_current_figures.py [--check] [--output DIR]

geometry, comparison, sensitivity, drift, runtime, refusals, calibration_details,
uncertainty_budget and numerical_checks are drawn by the functions of
panel/plot.py. Two figures are drawn here:

calibration  the noisy-source calibration panel, from panel/results/summary
dependence   refinement of the calibrated rectangle by sub-boxes, from
             refinement_gpu/results/summary/conditions.csv

Files are written as PDF, SVG and PNG into bounds/figures unless --output is
given. --check only tests that the input tables exist.
"""
import argparse,csv,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
S=ROOT/'panel/results/summary'
def check():
    required=[S/'A_by_condition.csv',S/'A_scale.csv',ROOT/'refinement_gpu/results/summary/conditions.csv']
    for p in required:assert p.is_file(),p

def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/(name+'.'+ext),dpi=240,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
def calibration():
 rows=list(csv.DictReader((S/'A_by_condition.csv').open()));sc=list(csv.DictReader((S/'A_scale.csv').open()))
 fig,axs=plt.subplots(1,3,figsize=(6.75,2.25));fig.subplots_adjust(left=.075,right=.985,bottom=.40,top=.89,wspace=.52)
 styles={'no_calibration':('#7e8791','-','o','Source only ($\\alpha_S=.05$)'), 'source_split_budget':('#8066a5','--','s','Split source ($\\alpha_S=.025$)'), 'noisy_calibration':('#227d91','-','^','Noisy calibration'), 'exact_source_oracle':('#b66739',':','D','Exact-source oracle')}
 used=[]
 for col,sig in enumerate([.05,.2]):
  ax=axs[col]
  for method,(color,ls,m,label) in styles.items():
   rr=sorted([r for r in rows if float(r['sigma'])==sig and r['pattern']=='broad' and r['method']==method],key=lambda r:float(r['factor']));assert len(rr)==6
   used.extend(rr);y=np.array([float(r['width']) for r in rr]);sd=np.array([float(r['width_fixture_sd']) for r in rr]);ax.plot(range(6),y,color=color,ls=ls,marker=m,ms=3,lw=1,label=label);ax.fill_between(range(6),y-sd,y+sd,color=color,alpha=.08)
  ax.set(title=f'Broad addition, SD {sig}',xticks=range(6),xticklabels=['1','1.001','1.05','1.25','2','3'],xlabel='Abundance factor',ylabel='Future response width');ax.tick_params(axis='x',labelrotation=45,labelsize=7)
 for sig,style in [(.05,'-'),(.2,'--')]:
  rr=sorted([r for r in sc if float(r['sigma'])==sig and r['pattern']=='broad'],key=lambda r:float(r['factor']));axs[2].plot(range(6),[int(r['upper_boundary'])/int(r['records']) for r in rr],style,marker='o',ms=3,label=f'SD {sig}')
 axs[2].set(title='Upper scale boundary',xticks=range(6),xticklabels=['1','1.001','1.05','1.25','2','3'],xlabel='Abundance factor',ylabel='Fraction of scale sets',ylim=(-.03,1.03));axs[2].tick_params(axis='x',labelrotation=45,labelsize=7);axs[2].legend(fontsize=6.7,loc='lower left')
 fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.025),fontsize=7.5)
 save(fig,'calibration')

def dependence():
    summary=[]
    with (ROOT/'refinement_gpu/results/summary/conditions.csv').open() as f:
        for row in csv.DictReader(f):
            summary.append({k: (v if k in ['backend','balanced'] else float(v) if v else None) for k,v in row.items()})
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
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'dependence.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check',action='store_true',help='only check that the input tables exist')
    parser.add_argument('--output',type=Path,default=ROOT/'figures',help='figure folder (default: bounds/figures)')
    args=parser.parse_args();check()
    if args.check:
        print('PASS: the input tables exist; nothing drawn')
    else:
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
        panel_plot=runpy.run_path(str(ROOT/'panel/plot.py'))
        for name in ['geometry','comparisons','appendix']:
            panel_plot[name].__globals__['OUT']=OUT
            panel_plot[name]()
        plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
        calibration();dependence()
        print('Figures written to',OUT)

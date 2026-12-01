#!/usr/bin/env python
"""Figures of the panel studies, from the tables of results/summary.

    python3 bounds/panel/plot.py

Writes PDF, SVG and PNG files into bounds/panel/figures: workflow, geometry,
comparison, calibration, sensitivity, drift, runtime, refusals (the failure
cases), calibration_details, uncertainty_budget and numerical_checks.
The geometry figure also reads FIG1, which `bounds/run.py figures` writes, and
WITNESSES; it and the numerical-checks figure are skipped when these are absent.
"""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'figures';S=ROOT/'results/summary'
FIG1=ROOT.parent/'figures/figure1_data.csv'    # two-target example curve of the 36-scenario study's first figure
WITNESSES=ROOT.parent/'benchmark/experiments/adversarial_verification.json'    # endpoint witnesses of the 36-scenario study
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
COL={'conservative':'#7e8791','sharp':'#227d91','profile':'#b66739','generic_box':'#8066a5','no_calibration':'#7e8791','noisy_calibration':'#227d91','exact_source_oracle':'#b66739','source_split_budget':'#8066a5'}
def read(name):return list(csv.DictReader((S/(name+'.csv')).open()))
def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/(name+'.'+ext),dpi=180,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
def workflow():
    fig,ax=plt.subplots(figsize=(6.75,2.15));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',fc=color,ec='#8596a1',lw=.7));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8.5)
    def arrow(a,b,color='#536675'):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1,color=color))
    box(.01,.72,.29,.25,'Calibrated source assay\n$Z_j$, known noise $\\sigma_j$\nSource/intervention $x,x^\\prime$','#e4f0f7')
    box(.35,.72,.29,.25,'Structural assumptions\nFixed affinities / background\nComplete changing competitors','#fff0df')
    box(.70,.72,.28,.25,'External restrictions\nScale $a\\in A$\nLoading drift $\\delta\\in D$','#e4f0f7')
    box(.015,.33,.24,.23,'Compatible models\nCommon source $q$, scale $a$\nPhysical reconstruction','#eee8f6')
    box(.30,.33,.19,.23,'Shared-shift set\n$H_{\\max}(r_L)=0$\n$H_{\\min}(r_U)=0$','#e5f2ec')
    box(.54,.33,.20,.23,'Target responses\nRestricted roots\n$[L_i,U_i]$','#e5f2ec')
    box(.79,.33,.195,.23,'Threshold decision\nAbove / below\nor abstain','#e5f2ec')
    for a,b in [((.15,.72),(.13,.56)),((.49,.72),(.18,.56)),((.80,.72),(.23,.56)),((.255,.445),(.30,.445)),((.49,.445),(.54,.445)),((.74,.445),(.79,.445))]:arrow(a,b)
    box(.015,.01,.45,.19,'Optional measured calibration under addition\nSame $q$: narrow $A$; future rectangle is an outer set','#e4f0f7');arrow((.13,.20),(.13,.33))
    ax.text(.735,.105,'Admissibility / numerical refusal\nFull range $[0,1]$ + abstention',ha='center',va='center',fontsize=8.5);arrow((.65,.33),(.73,.21))
    save(fig,'workflow')
def geometry():
    if not (FIG1.exists() and WITNESSES.exists()):print('geometry figure skipped; it needs',FIG1,'and',WITNESSES);return
    old=list(csv.DictReader(FIG1.open()));a=np.array([float(r['a']) for r in old]);y=np.array([[float(r['response_0']),float(r['response_1'])] for r in old]);q=np.array([float(old[0]['source_0']),float(old[0]['source_1'])]);w=json.loads(WITNESSES.read_text())['witnesses']
    fig,axs=plt.subplots(1,3,figsize=(6.75,1.8),layout='constrained')
    ax=axs[0]
    for j,c in enumerate(['#227d91','#b66739']):ax.semilogx(a,y[:,j],color=c,label=f'response {j}');ax.axhline(q[j],color=c,ls=':',lw=1)
    ax.set(xlabel='Compatible scale $a$',ylabel='Fraction',title='Same source, different response');ax.legend()
    ax=axs[1];ax.plot(y[:,0],y[:,1],color='#227d91');rstar=(26.4+np.sqrt(26.4**2+4*23.8*23.4))/(2*23.8);ends=np.array([q,rstar*q/(1-q+rstar*q)]);ax.add_patch(Rectangle(ends.min(0),*(ends.max(0)-ends.min(0)),fill=False,ls=':',ec='#a0a0a0'));ax.scatter(ends[:,0],ends[:,1],facecolors='white',edgecolors='#227d91',zorder=4);ax.set(xlabel='Response 0',ylabel='Response 1',title='Joint curve, not a product')
    ax=axs[2];cl=np.array([r['claimed'] for r in w]);ind=np.array([r['independent'] for r in w]);ax.plot([0,1],[0,1],color='#aaa',lw=1);ax.scatter(cl,ind,s=8,color='#227d91');ax.set(xlabel='Restricted-root endpoint',ylabel='Physical witness response',title='60 extremizers');ax.text(.04,.88,'max error $1.17\\!\\times\\!10^{-12}$',transform=ax.transAxes,fontsize=8)
    save(fig,'geometry')
def comparisons():
    rows=read('B_by_cell');paired=read('B_paired_by_cell');fig,axs=plt.subplots(2,3,figsize=(6.75,3.1),layout='constrained')
    for method in ['conservative','sharp','profile']:
        rs=sorted([r for r in rows if r['method']==method],key=lambda r:int(r['cell']));x=np.array([int(r['cell']) for r in rs])
        for ax,metric,title in [(axs[0,0],'coverage','Joint coverage'),(axs[0,1],'width','Mean response width'),(axs[0,2],'mean_ms','CPU wall time (ms)'),(axs[1,1],'abstention','Decision abstention')]:
            y=np.array([float(r[metric]) for r in rs]);sd=np.array([float(r[metric+'_fixture_sd']) for r in rs]);ax.errorbar(x,y,yerr=sd,marker='o',ms=3,lw=1,color=COL[method],label=method,capsize=2);ax.set(title=title,xticks=range(6),xlabel='Cell')
    axs[0,0].axhline(.95,ls=':',c='black',lw=.8);axs[0,0].set_ylim(.9,1.015);axs[0,2].set_yscale('log');axs[0,1].legend()
    ps=[r for r in paired if r['method']=='sharp'];axs[1,0].bar([int(r['cell']) for r in ps],[100*float(r['relative_gain']) for r in ps],color=COL['sharp']);axs[1,0].axhline(.4066,ls=':',color='black');axs[1,0].set(title='Paired sharpening (%)',xlabel='Cell',xticks=range(6));axs[1,0].text(.04,.93,'dotted: mean-width ratio, 36-scenario study',transform=axs[1,0].transAxes,fontsize=7,va='top')
    old=read('core_gains');axs[1,2].bar(range(36),[100*float(r['relative_gain']) for r in old],color='#7e8791');axs[1,2].set(title='36-scenario study',xlabel='Scenario',ylabel='Gain (%)')
    save(fig,'comparison')
def calibration():
    rs=read('A_by_condition');sc=read('A_scale');fig,axs=plt.subplots(1,3,figsize=(6.75,1.9),layout='constrained');factors=[1,1.001,1.05,1.25,2,3]
    for col,sig in enumerate([.05,.2]):
        ax=axs[col]
        for method in ['no_calibration','noisy_calibration','exact_source_oracle']:
            rr=sorted([r for r in rs if float(r['sigma'])==sig and r['pattern']=='broad' and r['method']==method],key=lambda r:float(r['factor']));ax.plot(range(6),[float(r['width']) for r in rr],marker='o',ms=3,color=COL[method],label=method.replace('_',' '));sd=np.array([float(r['width_fixture_sd']) for r in rr]);y=np.array([float(r['width']) for r in rr]);ax.fill_between(range(6),y-sd,y+sd,color=COL[method],alpha=.1)
        ax.set(title=f'Broad addition, SD {sig}',xticks=range(6),xticklabels=['1','1.001','1.05','1.25','2','3'],xlabel='Abundance factor',ylabel='Held-out width');ax.tick_params(axis='x',labelrotation=45)
    axs[0].legend(fontsize=6.7)
    for sig,style in [(.05,'-'),(.2,'--')]:
        rr=sorted([r for r in sc if float(r['sigma'])==sig and r['pattern']=='broad'],key=lambda r:float(r['factor']));axs[2].plot(range(6),[int(r['upper_boundary'])/int(r['records']) for r in rr],style,marker='o',ms=3,label=f'SD {sig}')
    axs[2].set(title='External upper boundary',xticks=range(6),xticklabels=['1','1.001','1.05','1.25','2','3'],xlabel='Abundance factor',ylabel='Fraction of scale sets',ylim=(-.03,1.03));axs[2].tick_params(axis='x',labelrotation=45);axs[2].legend();save(fig,'calibration')
def appendix():
    rs=read('C_sensitivity');fig,axs=plt.subplots(1,3,figsize=(6.75,2),layout='constrained')
    for typ in ['affinity_global','affinity_subset','background','omitted']:
        rr=sorted([r for r in rs if r['kind']==typ],key=lambda r:float(r['severity']));x=[float(r['severity']) for r in rr];x=np.array(x)-(1 if 'affinity' in typ else 0)
        for ax,key in [(axs[0],'coverage'),(axs[1],'abstention')]:ax.plot(x,[float(r[key]) for r in rr],marker='o',ms=3,label=typ.replace('_',' '))
        axs[2].plot(x,[int(r['false_decisions'])/(1000*9) for r in rr],marker='o',ms=3,label=typ)
    for ax,title in zip(axs,['Joint coverage','Abstention','False decision fraction']):ax.set(xlabel='Fractional departure (design-specific)',title=title)
    axs[0].legend(fontsize=6.5);save(fig,'sensitivity')
    fig,axs=plt.subplots(1,3,figsize=(6.75,2),layout='constrained')
    for dr in [0,.01]:
        rr=sorted([r for r in rs if r['kind']=='loading' and float(r['declared_drift_ratio'])==dr],key=lambda r:float(r['severity']))
        for ax,key in zip(axs,['coverage','width','fallbacks']):ax.plot([float(r['severity']) for r in rr],[float(r[key])/(1000 if key=='fallbacks' else 1) for r in rr],marker='o',ms=3,label=f'allowed $|\\delta|/S\\leq${dr}');ax.set(xlabel='Actual $\\delta/M$',title={'fallbacks':'full-range reports'}.get(key,key))
    axs[0].legend(fontsize=6.5);save(fig,'drift')
    rs=read('runtime');fig,ax=plt.subplots(figsize=(5,2.4),layout='constrained')
    for kind in ['shift','one','five','all']:
        rr=[r for r in rs if int(r['k'])==({'shift':0,'one':1,'five':5}.get(kind,int(r['n'])))];ax.loglog([int(r['n']) for r in rr],[float(r['median_ms']) for r in rr],marker='o',label=kind)
    ax.set(xlabel='Competitors $n$',ylabel='Median milliseconds',title='Cost depends on requested targets $k$');ax.legend();save(fig,'runtime')
    rr=read('refusal');fig,axs=plt.subplots(1,2,figsize=(6.75,2.5),layout='constrained');names=[r['case'].replace('_','\n') for r in rr]
    for key in ['coverage','abstention']:axs[0].plot(range(len(rr)),[float(r[key]) for r in rr],marker='o',label=key)
    axs[1].bar(range(len(rr)),[int(r['fallbacks'])/int(r['records']) for r in rr],color='#b66739');axs[0].legend()
    for ax,title in zip(axs,['Coverage and abstention, all observations','Rate of full-range reports']):ax.set(xticks=range(len(rr)),xticklabels=names,ylim=(-.04,1.04),title=title);ax.tick_params(axis='x',labelsize=7)
    save(fig,'refusals')
    rr=read('A_by_condition');fig,axs=plt.subplots(2,2,figsize=(6.75,3.8),layout='constrained')
    for ax,(pattern,sig) in zip(axs.flat,[(p,s) for p in ['sparse','broad'] for s in [.05,.2]]):
        for method in ['no_calibration','source_split_budget','noisy_calibration','exact_source_oracle']:
            sub=sorted([r for r in rr if r['pattern']==pattern and float(r['sigma'])==sig and r['method']==method],key=lambda r:float(r['factor']));ax.plot(range(6),[float(r['width']) for r in sub],label=method.replace('_',' '),color=COL[method]);ax.set(title=f'{pattern}, SD {sig}',xticks=range(6),xticklabels=['1','1.001','1.05','1.25','2','3'],ylabel='Width')
    axs[0,0].legend(fontsize=6.7);save(fig,'calibration_details')
    rr=read('B_budget_by_fixture');fig,ax=plt.subplots(figsize=(6.75,2.2),layout='constrained')
    for method in ['exact_q_known_a','exact_q_bounded_a','noisy_q_known_a']:
        y=[np.mean([float(r['width']) for r in rr if int(r['cell'])==c and r['method']==method]) for c in range(6)];ax.plot(range(6),y,marker='o',label=method.replace('_',' '))
    bc=read('B_by_cell');ax.plot(range(6),[float(next(r for r in bc if int(r['cell'])==c and r['method']=='sharp')['width']) for c in range(6)],marker='o',label='noisy q, bounded a');ax.set(xlabel='Cell',ylabel='Width',title='Uncertainty budget (known scale is oracle)');ax.legend(ncol=2,fontsize=7);save(fig,'uncertainty_budget')
    if not WITNESSES.exists():print('numerical-checks figure skipped; it needs',WITNESSES);return
    w=json.loads(WITNESSES.read_text())['witnesses'];fig,axs=plt.subplots(1,2,figsize=(6.75,2),layout='constrained');axs[0].semilogy([r['absolute_error']+1e-17 for r in w],'.');axs[0].set(xlabel='Witness index',ylabel='Absolute response error')
    pr=read('B_paired_by_fixture');gg=[r for r in pr if r['method']=='generic_box'];axs[1].semilogy([float(r['max_generic_error'])+1e-17 for r in gg],'.');axs[1].set(xlabel='Small-panel fixture/cell',ylabel='Largest same-box endpoint gap');save(fig,'numerical_checks')
if __name__=='__main__':
    workflow();geometry()
    if (S/'B_by_cell.csv').exists():comparisons();calibration();appendix()

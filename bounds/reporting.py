"""Summaries and figures of the 36-scenario study, from its saved records.

summarize()  reads results/<run_id>/replicates.jsonl of the core, calibration,
             baselines, sensitivity and runtime runs and writes the tables of
             results/summary
figures()    draws three figures from results/summary into bounds/figures

Both are called through `bounds/run.py`, which sets the import path.
"""
from pathlib import Path
import csv,json,math,collections
import numpy as np
from scipy.special import expit,logit
from experiments import wilson,fixture
from riscpool import identification as I
ROOT=Path(__file__).resolve().parent

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows([{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows])

def records(name):
    p=ROOT/'results'/name/'replicates.jsonl'
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

def summarize():
    outdir=ROOT/'results/summary';outdir.mkdir(exist_ok=True)
    core=records('core');groups=collections.defaultdict(list);plugins=collections.defaultdict(list);decgroups=collections.defaultdict(list)
    for r in core:
        if r['status']!='OK':continue
        v=r['values']
        for m in v['methods']:
            key=(v['scenario'],m['method']);groups[key].append((v,m))
            for d in m['decisions']:decgroups[(v['scenario'],m['method'],d['threshold'])].append(d)
        for p in v['plugin_fits']:plugins[(v['scenario'],p['a_ratio'])].append(p)
    table=[]
    for (s,method),rows in sorted(groups.items()):
        v=rows[0][0];ms=[m for _,m in rows];k=sum(m['simultaneous_covered'] for m in ms);ci=wilson(k,len(ms))
        table.append(dict(scenario=s,n=v['n'],sigma=v['sigma'],true_a_ratio=v['a_ratio'],perturbation=v['perturbation'],method=method,replicates=len(ms),simultaneous_covered=k,coverage=k/len(ms),coverage_ci_lower=ci[0],coverage_ci_upper=ci[1],marginal_coverage=np.mean([m['marginal_coverage_fraction'] for m in ms]),mean_width=np.mean([m['width_mean'] for m in ms]),median_seconds=np.median([m['elapsed_s'] for m in ms]),mean_seconds=np.mean([m['elapsed_s'] for m in ms]),source_coverage=np.mean([v['simultaneous_source_covered'] for v,_ in rows])))
    write_csv(outdir/'core.csv',table)
    write_csv(outdir/'plugins.csv',[{'scenario':s,'a_ratio':a,'replicates':len(rs),'mean_mse':np.mean([r['mse'] for r in rs]),'mean_seconds':np.mean([r['elapsed_s'] for r in rs])} for (s,a),rs in sorted(plugins.items())])
    decisions=[]
    for (s,m,t),rs in sorted(decgroups.items()):
        total=5*len(rs);false=sum(r['any_false'] for r in rs);ci=wilson(false,len(rs))
        decisions.append(dict(scenario=s,method=m,threshold=t,replicates=len(rs),any_false_replicates=false,false_replicate_ci=ci,correct_determinate_fraction=sum(r['correct_determinate'] for r in rs)/total,false_determinate_fraction=sum(r['false_determinate'] for r in rs)/total,abstention_fraction=sum(r['undetermined'] for r in rs)/total))
    write_csv(outdir/'decisions.csv',decisions)
    calgroups=collections.defaultdict(list)
    for r in records('calibration'):
        if r['status']=='OK':v=r['values'];calgroups[(v['kind'],v['sigma'])].append(v)
    cal=[]
    for (kind,sigma),vs in sorted(calgroups.items()):
        k=sum(v['covered'] for v in vs);n=len(vs);ci=wilson(k,n);valid=[v['width'] for v in vs if v['width'] is not None]
        cal.append(dict(kind=kind,sigma=sigma,replicates=n,covered=k,coverage=k/n,coverage_ci_lower=ci[0],coverage_ci_upper=ci[1],mean_prediction_width_nonempty=np.mean(valid) if valid else None,before_width=vs[0]['before'][1]-vs[0]['before'][0],empty=sum(v['empty'] for v in vs),unbounded=sum(v['unbounded'] for v in vs)))
    write_csv(outdir/'calibration.csv',cal)
    bg=collections.defaultdict(list)
    for r in records('baselines'):
        if r['status']=='OK':bg[r['values']['kind']].append(r)
    bas=[];fitrows=[]
    for kind,rs in sorted(bg.items()):
        vs=[r['values'] for r in rs];k=sum(v['covered'] for v in vs);ci=wilson(k,len(vs));allfits=[f for v in vs for f in v['fit']['fits']]
        for r in rs:
            for f in r['values']['fit']['fits']:fitrows.append({'kind':kind,'replicate':r['values']['replicate'],**f})
        bas.append(dict(kind=kind,replicates=len(vs),covered=k,coverage=k/len(vs),coverage_ci_lower=ci[0],coverage_ci_upper=ci[1],mean_width=np.mean([v['width'] for v in vs if v['width'] is not None]),fit_attempts=len(allfits),failed_fit_attempts=sum(not f['success'] for f in allfits),missing_interval_replicates=sum(v['width'] is None for v in vs),max_endpoint_error=max([v['endpoint_error'] for v in vs if v['endpoint_error'] is not None]or[None]),mean_seconds=np.mean([r['elapsed_s'] for r in rs]),interpretation='local optimizer only; profile chi-square cutoff asymptotic' if kind=='profile' else 'same box; compare to proved endpoint'))
    write_csv(outdir/'baselines.csv',bas);write_csv(outdir/'all_optimizer_attempts.csv',fitrows)
    sg=collections.defaultdict(list)
    for r in records('sensitivity'):
        if r['status']=='OK':
            v=r['values'];key=v.get('mode',str(v.get('delta_ratios')))
            for m in v['methods']:sg[(v['kind'],key,m['method'])].append(m)
    sens=[]
    for (kind,mode,method),ms in sorted(sg.items()):
        k=sum(m['simultaneous_covered'] for m in ms);ci=wilson(k,len(ms))
        sens.append(dict(kind=kind,condition=mode,method=method,replicates=len(ms),coverage=k/len(ms),coverage_ci_lower=ci[0],coverage_ci_upper=ci[1],mean_width=np.mean([m['width_mean'] for m in ms])))
    write_csv(outdir/'sensitivity.csv',sens)
    rt=collections.defaultdict(list)
    for r in records('runtime'):
        if r['status']=='OK':rt[r['values']['n']].append(r['values'])
    runtime=[dict(n=n,repeats=len(vs),shift_median_seconds=np.median([v['shift_seconds'] for v in vs]),five_target_median_seconds=np.median([v['five_target_seconds'] for v in vs])) for n,vs in sorted(rt.items())]
    write_csv(outdir/'runtime.csv',runtime)
    main=[]
    for method in ['conservative','sharp']:
        ts=[r for r in table if r['method']==method]
        if ts:main.append(dict(method=method,replicates=sum(r['replicates'] for r in ts),covered=sum(r['simultaneous_covered'] for r in ts),min_scenario_coverage=min(r['coverage'] for r in ts),max_scenario_coverage=max(r['coverage'] for r in ts),mean_width=np.mean([r['mean_width'] for r in ts]),mean_seconds=np.mean([r['mean_seconds'] for r in ts])))
    write_csv(outdir/'main_comparison.csv',main)
    totals=[]
    for name in ['smoke','core','calibration','baselines','sensitivity','runtime']:
        p=ROOT/'results'/name/'completion.json'
        if p.exists():totals.append({'run_id':name,**json.loads(p.read_text())})
    output={'core':main,'calibration':cal,'baselines':bas,'runtime':runtime,'resources':totals,'coverage_scope':'Wilson intervals within each fixed scenario; no target pseudo-replication; aggregate min/max are descriptive','fit_counts':{'constrained_optimizer_attempts':sum(b['fit_attempts'] for b in bas),'failed_optimizer_attempts':sum(b['failed_fit_attempts'] for b in bas),'arbitrary_scale_core_plugin_estimates':sum(len(r['values'].get('plugin_fits',[])) for r in core if r['status']=='OK'),'neural_training':0}}
    (outdir/'summary.json').write_text(json.dumps(I.json_safe(output),indent=2,allow_nan=False));print(json.dumps(I.json_safe(output),indent=2))

def figures(results):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    out=ROOT/'figures';out.mkdir(exist_ok=True);summary=json.loads((results/'summary/summary.json').read_text())
    # Figure 1 contains only deterministic mathematical examples, not assay data.
    q=np.array([.25,.7]);x=np.array([2.,3.]);xp=np.array([5.,1.]);a_values=np.logspace(-4,4,160);rows=[]
    for a in a_values:
        w=I.reconstruct_witness(q,x,xp,a,beta=.2);rows.append({'a':a,'r':w['root']['r'],'response_0':w['response'][0],'response_1':w['response'][1],'K0':w['K'][0],'K1':w['K'][1],'M':w['M'],'source_0':q[0],'source_1':q[1]})
    write_csv(out/'figure1_data.csv',rows)
    fig,ax=plt.subplots(1,3,figsize=(9,2.5));colors=['#267d9a','#cc6b35']
    for i in range(2):ax[0].semilogx(a_values,[q[i]]*len(rows),color=colors[i],label=f'Target {i+1}');ax[1].semilogx(a_values,[r[f'response_{i}'] for r in rows],color=colors[i])
    ax[0].set(xlabel='Compatible scale a',ylabel='Source fraction',ylim=(0,1),title='Same measured profile');ax[0].legend(frameon=False,fontsize=8)
    ax[1].set(xlabel='Compatible scale a',ylabel='Intervention fraction',ylim=(0,1),title='Different responses')
    ax[2].plot([r['response_0'] for r in rows],[r['response_1'] for r in rows],color='#267d9a');ex=I.identified_set_exact(q,x,xp)
    for r in [ex['lower'],ex['upper']]:p=I.transport(q,r);ax[2].plot(*p,'o',mfc='white',mec='#267d9a',ms=6)
    ax[2].set(xlabel='Target 1 response',ylabel='Target 2 response',title='Sharp joint curve')
    fig.tight_layout()
    for ext in ['pdf','svg','png']:fig.savefig(out/f'figure1.{ext}',dpi=180)
    plt.close(fig)
    core=list(csv.DictReader((results/'summary/core.csv').open()));fig,ax=plt.subplots(1,3,figsize=(9,2.7))
    for j,method in enumerate(['conservative','sharp']):
        rows=[r for r in core if r['method']==method];xx=np.arange(len(rows))+(j-.5)*.15;y=np.array([float(r['coverage']) for r in rows]);lo=np.array([float(r['coverage_ci_lower']) for r in rows]);hi=np.array([float(r['coverage_ci_upper']) for r in rows]);ax[0].errorbar(xx,y,yerr=[y-lo,hi-y],fmt='.',ms=3,elinewidth=.5,color=colors[j],label=method)
    ax[0].axhline(.95,color='.5',ls='--',lw=.8);ax[0].set(xlabel='Scenario (36)',ylabel='Five-target coverage',ylim=(.85,1.01));ax[0].legend(frameon=False,fontsize=7,loc='lower left')
    for j,m in enumerate(summary['core']):ax[1].bar(j,m['mean_width'],color=colors[j])
    ax[1].set(xticks=[0,1],xticklabels=['Conservative','Sharp'],ylabel='Mean response interval width')
    rt=summary['runtime'];ax[2].loglog([r['n'] for r in rt],[r['shift_median_seconds']*1000 for r in rt],'o-',label='Common shift');ax[2].loglog([r['n'] for r in rt],[r['five_target_median_seconds']*1000 for r in rt],'s-',label='Five responses');ax[2].set(xlabel='Competitors n',ylabel='Median CPU wall time (ms)');ax[2].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    for ext in ['pdf','svg','png']:fig.savefig(out/f'figure2.{ext}',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(9,2.7));cal=summary['calibration'];kinds=['informative','near_null','no_op']
    for j,sigma in enumerate([.05,.2]):
        rs=[next(r for r in cal if r['kind']==kind and r['sigma']==sigma) for kind in kinds]
        ax[0].bar(np.arange(3)+(j-.5)*.32,[r['mean_prediction_width_nonempty'] for r in rs],width=.3,label=f'logit SD {sigma}',color=colors[j]);ax[1].bar(np.arange(3)+(j-.5)*.32,[r['unbounded']/r['replicates'] for r in rs],width=.3,color=colors[j])
    ax[0].axhline(cal[0]['before_width'],ls='--',color='.5',label='Before calibration');ax[0].set(ylabel='Held-out response width',xticks=range(3),xticklabels=['Informative','Near-null','No-op']);ax[0].legend(frameon=False,fontsize=6)
    ax[1].set(ylabel='Unbounded scale-set fraction',xticks=range(3),xticklabels=['Informative','Near-null','No-op'],ylim=(0,1.05))
    sens=list(csv.DictReader((results/'summary/sensitivity.csv').open()));rs=[r for r in sens if r['kind']=='loading_box' and r['method']=='sharp'];labels=[r['condition'] for r in rs]
    ax[2].bar(range(len(rs)),[float(r['mean_width']) for r in rs],color='#267d9a');ax[2].set(xticks=range(len(rs)),xticklabels=labels,ylabel='Mean response width',xlabel='Allowed absolute drift / sum x');ax[2].tick_params(axis='x',labelsize=6)
    fig.tight_layout()
    for ext in ['pdf','svg','png']:fig.savefig(out/f'figure3.{ext}',dpi=180)
    plt.close(fig)
    (out/'captions.md').write_text('''Figure 1. Deterministic synthetic example. Compatible a,K,M parameterizations reproduce the same source fractions and differ after the same abundance intervention. Each candidate holds its own loaded pool fixed. Open circles denote nonattained limiting endpoints of the joint curve; the marginal product is not the joint set. Data: figure1_data.csv.

Figure 2. Synthetic known-noise Gaussian logit assay. Each of 36 scenarios has 200 independent measurement vectors and five fixed targets. Error bars are scenario-wise 95% Wilson Monte Carlo intervals, not uncertainty across targets. Widths average the balanced core design. Runtime is measured separately over 20 repetitions at each n. Generic local optimization and asymptotic profile likelihood have restricted comparison scopes and are tabulated separately; these panels do not establish their global validity. Data: results/summary/core.csv, main_comparison.csv, runtime.csv.

Figure 3. Synthetic exact-baseline calibration and loading sensitivity. Held-out width is conditional on nonempty calibration sets; empty and unbounded counts are reported in the complete table. Near-null and no-op calibration can leave the scale unbounded. Drift panels use separate midpoint physical truths within each disclosed additive interval; they are sensitivity experiments rather than repeated measurements of one unchanged intervention. Data: results/summary/calibration.csv and sensitivity.csv.
''')
    print('Saved three vector figures, PNG previews, data tables and separate captions')

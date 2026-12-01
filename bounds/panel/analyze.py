#!/usr/bin/env python
"""Summary tables of the panel studies, with system-level comparison uncertainty.

    python3 bounds/panel/analyze.py

Reads results/<stage>_full/replicates.jsonl for the stages of run.py, the
completion.json of every results folder and ../results/summary/core.csv (the
36-scenario study), and writes the CSV tables and overview.json of
results/summary. A table whose stage has no saved records is not rewritten.
"""
import csv,json,math,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t as student
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT));from run import wilson
OUT=ROOT/'results/summary';OUT.mkdir(exist_ok=True)

def rows(stage):
    p=ROOT/f'results/{stage}_full/replicates.jsonl'
    return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
def csvout(name,rs):
    if not rs:return
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rs)
def interval(v):
    a=np.asarray(v);m=float(a.mean());sd=float(a.std(ddof=1)) if len(a)>1 else 0.;rad=student.ppf(.975,len(a)-1)*sd/math.sqrt(len(a)) if len(a)>1 else 0.
    return m,sd,m-rad,m+rad

def summarize(groups,keys):
    rs=[]
    for key,ms in sorted(groups.items()):
        k=sum(m['joint_covered'] for m in ms);n=len(ms);ci=wilson(k,n);non=[m['width_nonempty'] for m in ms if m['width_nonempty'] is not None]
        rs.append(dict(zip(keys,key))|dict(records=n,covered=k,coverage=k/n,mc_wilson_lower=ci[0],mc_wilson_upper=ci[1],marginal_coverage=np.mean([m['marginal_coverage'] for m in ms]),width=np.mean([m['width'] for m in ms]),median_width=np.median([m['width'] for m in ms]),width_nonempty=np.mean(non) if non else None,abstention=np.mean([m['abstention'] for m in ms]),false_decisions=sum(m['false_decisions'] for m in ms),decision_count=sum(m['decision_count'] for m in ms),fallbacks=sum(m['status']=='fallback' for m in ms),empty=sum(m['status']=='empty' for m in ms),mean_ms=1000*np.mean([m['elapsed_s'] for m in ms]),failed_starts=sum(m.get('failed_starts',0) for m in ms),starts=sum(m.get('starts',0) for m in ms)))
    return rs

def main():
    b=rows('B');g=defaultdict(list);budget=defaultdict(list);paired=defaultdict(list);attempts=[];points=defaultdict(list)
    for r in b:
        if r['status']!='OK':continue
        v=r['values'];ms={m['method']:m for m in v['methods']}
        for name,m in ms.items():g[(v['cell'],v['fixture'],name)].append(m)
        for m in v['budget']:budget[(v['cell'],v['fixture'],m['method'])].append(m)
        for name in ['sharp','profile','generic_box']:
            if name in ms:
                c,s=ms['conservative'],ms[name];paired[(v['cell'],v['fixture'],name)].append({'difference':c['width']-s['width'],'relative':(c['width']-s['width'])/c['width'],'equal':abs(c['width']-s['width'])<1e-8,'error':s.get('max_endpoint_error',0)})
        for name,fs in v['optimizer_results'].items():
            for target,f in zip(v['targets'],fs):
                for fit in f['fits']:attempts.append(dict(cell=v['cell'],fixture=v['fixture'],replicate=v['replicate'],method=name,target=target,**{k:v for k,v in fit.items() if k!='parameters'}))
        for p in v['point_fits']:points[(v['cell'],p['a_ratio'])].append(p['mse'])
    br=summarize(g,['cell','fixture','method']);csvout('B_by_fixture',br);csvout('B_budget_by_fixture',summarize(budget,['cell','fixture','method']));csvout('optimizer_attempts',attempts)
    cellgroup=defaultdict(list)
    for r in br:cellgroup[(r['cell'],r['method'])].append(r)
    cellrows=[]
    for (cell,method),rs in sorted(cellgroup.items()):
        o=dict(cell=cell,method=method,fixtures=len(rs),records=sum(r['records'] for r in rs))
        for m in ['coverage','marginal_coverage','width','abstention','mean_ms']:
            av,sd,lo,hi=interval([r[m] for r in rs]);o.update({m:av,m+'_fixture_sd':sd,m+'_fixture_ci_lower':lo,m+'_fixture_ci_upper':hi})
        for m in ['covered','false_decisions','decision_count','fallbacks','empty','failed_starts','starts']:o[m]=sum(r[m] for r in rs)
        cellrows.append(o)
    csvout('B_by_cell',cellrows)
    pr=[]
    for (cell,fi,name),ps in sorted(paired.items()):pr.append(dict(cell=cell,fixture=fi,method=name,absolute_gain=np.mean([p['difference'] for p in ps]),relative_gain=np.mean([p['relative'] for p in ps]),equality_fraction=np.mean([p['equal'] for p in ps]),max_generic_error=max(p['error'] for p in ps)))
    csvout('B_paired_by_fixture',pr);pc=defaultdict(list)
    for r in pr:pc[(r['cell'],r['method'])].append(r)
    prc=[]
    for (cell,name),rs in sorted(pc.items()):
        o=dict(cell=cell,method=name)
        for m in ['absolute_gain','relative_gain','equality_fraction']:
            av,sd,lo,hi=interval([r[m] for r in rs]);o.update({m:av,m+'_sd':sd,m+'_ci_lower':lo,m+'_ci_upper':hi})
        prc.append(o)
    csvout('B_paired_by_cell',prc);csvout('B_point_diagnostics',[dict(cell=k[0],a_ratio=k[1],records=len(v),mse=np.mean(v)) for k,v in sorted(points.items())])
    a=rows('A');ag=defaultdict(list);scale=defaultdict(list)
    for r in a:
        if r['status']!='OK':continue
        v=r['values']
        for m in v['methods']:ag[(v['fixture'],v['sigma'],v['pattern'],v['factor'],m['method'])].append(m)
        if v['calibration']:scale[(v['sigma'],v['pattern'],v['factor'])].append(v['calibration'])
    ar=summarize(ag,['fixture','sigma','pattern','factor','method']);csvout('A_by_fixture',ar);aa=defaultdict(list)
    for r in ar:aa[(r['sigma'],r['pattern'],r['factor'],r['method'])].append(r)
    ars=[]
    for key,rs in sorted(aa.items()):
        o=dict(zip(['sigma','pattern','factor','method'],key));o.update(fixtures=len(rs),records=sum(r['records'] for r in rs))
        for m in ['coverage','width','abstention','mean_ms']:
            av,sd,lo,hi=interval([r[m] for r in rs]);o.update({m:av,m+'_fixture_sd':sd,m+'_ci_lower':lo,m+'_ci_upper':hi})
        for m in ['covered','false_decisions','fallbacks','empty']:o[m]=sum(r[m] for r in rs)
        nonweights=[r['records']-r['empty'] for r in rs];o['width_nonempty']=sum((r['width_nonempty']or 0)*w for r,w in zip(rs,nonweights))/max(1,sum(nonweights));o['median_of_fixture_medians']=float(np.median([r['median_width'] for r in rs]));ars.append(o)
    csvout('A_by_condition',ars);sc=[]
    for key,cs in sorted(scale.items()):
        good=[c for c in cs if c['status']=='interval'];w=[c['upper']-c['lower'] for c in good]
        sc.append(dict(zip(['sigma','pattern','factor'],key))|dict(records=len(cs),empty=len(cs)-len(good),lower_boundary=sum(c['external_boundary'][0] for c in good),upper_boundary=sum(c['external_boundary'][1] for c in good),width_nonempty=np.mean(w) if w else None,median_width_nonempty=np.median(w) if w else None,unbounded=0))
    csvout('A_scale',sc)
    cg=defaultdict(list)
    for r in rows('C'):
        if r['status']=='OK':
            for v in r['values']['variants']:cg[(v['kind'],v['severity'],v['declared_drift_ratio'],r['values']['fixture'],v['in_model'])].append(v)
    cr=summarize(cg,['kind','severity','declared_drift_ratio','fixture','in_model']);csvout('C_by_fixture',cr);cgroup=defaultdict(list)
    for r in cr:cgroup[(r['kind'],r['severity'],r['declared_drift_ratio'],r['in_model'])].append(r)
    crows=[]
    for key,rs in sorted(cgroup.items()):
        o=dict(zip(['kind','severity','declared_drift_ratio','in_model'],key));o.update(records=sum(r['records'] for r in rs))
        for m in ['coverage','width','abstention']:
            av,sd,lo,hi=interval([r[m] for r in rs]);o.update({m:av,m+'_ci_lower':lo,m+'_ci_upper':hi})
        o.update(false_decisions=sum(r['false_decisions'] for r in rs),fallbacks=sum(r['fallbacks'] for r in rs));crows.append(o)
    csvout('C_sensitivity',crows)
    rg=defaultdict(list)
    for r in rows('refusal'):
        if r['status']=='OK':rg[(r['values']['case'],)].append(r['values'])
    csvout('refusal',summarize(rg,['case']))
    rtg=defaultdict(list)
    for r in rows('runtime'):
        if r['status']=='OK':v=r['values'];rtg[(v['n'],v['k'])].append(v['elapsed_s'])
    csvout('runtime',[dict(n=k[0],k=k[1],repeats=len(v),median_ms=1000*np.median(v),mean_ms=1000*np.mean(v),sd_ms=1000*np.std(v,ddof=1)) for k,v in sorted(rtg.items())])
    glob=[]
    for r in rows('global'):
        if r['status']=='OK':
            v=r['values'];match=next((r['values'] for r in b if r['status']=='OK' and r['values']['cell']==v['cell'] and r['values']['fixture']==0 and r['values']['replicate']==0),None)
            if match:
                fr=match['optimizer_results']['profile'][match['targets'].index(v['target'])];v['local_response']=fr[v['side']];v['DE_minus_local']=v['response']-v['local_response']
            glob.append(v)
    csvout('global_reference',glob)
    old=list(csv.DictReader((ROOT.parent/'results/summary/core.csv').open()));gains=[]
    for s in range(36):
        c=next(r for r in old if int(r['scenario'])==s and r['method']=='conservative');sh=next(r for r in old if int(r['scenario'])==s and r['method']=='sharp');cw,sw=float(c['mean_width']),float(sh['mean_width'])
        gains.append(dict(scenario=s,n=int(c['n']),sigma=float(c['sigma']),a_ratio=float(c['true_a_ratio']),perturbation=c['perturbation'],conservative_width=cw,sharp_width=sw,absolute_gain=cw-sw,relative_gain=(cw-sw)/cw,effectively_equal=abs(cw-sw)<1e-8))
    csvout('core_gains',gains)
    resources=[]
    for p in (ROOT/'results').glob('*/completion.json'):resources.append(json.loads(p.read_text()))
    csvout('resources',resources)
    overview=dict(completed_stages=[r['stage']+('_pilot' if r['pilot'] else '_full') for r in resources],record_cpu_s=sum(r['record_cpu_s'] for r in resources),record_wall_s=sum(r['record_wall_s'] for r in resources),failed_records=sum(r['failed_records'] for r in resources),optimizer_starts_B=len(attempts),failed_optimizer_starts_B=sum(not r['success'] for r in attempts),core_mean_relative_gain_from_means=1-np.mean([r['sharp_width'] for r in gains])/np.mean([r['conservative_width'] for r in gains]),core_equal_scenarios=sum(r['effectively_equal'] for r in gains))
    (OUT/'overview.json').write_text(json.dumps(overview,indent=2));print(json.dumps(overview,indent=2))
if __name__=='__main__':main()

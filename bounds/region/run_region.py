#!/usr/bin/env python
"""The jointly calibrated region on the matched six-condition panel.

Arms per replicate: conservative and sharp (report_response), region
(riscpool.region, tau=0.6, rho=0.7) and profile (local SLSQP projection of the
chi2_1(.975) likelihood ball, as in bounds/panel/run.py). Fixtures and noise
use the seeding of the panel's stage B, rng(10, family, fi) and
rng(30, family, fi, rep) under panel.json's seed, so the records are paired
with bounds/panel/results/B_full.

    python3 bounds/region/run_region.py run [--pilot]
    python3 bounds/region/run_region.py summarize [--pilot]

run appends to results/region_full/replicates.jsonl (--pilot: one system and
two replicates per cell, into results/region_pilot) and then summarizes.
summarize writes by_cell.csv and comparison.json into results/summary
(--pilot: results/summary/pilot).
"""
import argparse,csv,json,math,resource,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.stats import chi2
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO/'src'),str(ROOT.parent)]
from riscpool import identification as I
from riscpool import identification_reporting as R
from riscpool import region as G
from experiments import physical,constrained_extrema
# Same content as bounds/panel/configs/panel.json.
C=json.loads((ROOT/'configs/panel.json').read_text())
TAU,RHO=0.6,0.7
ARMS=['conservative','sharp','region','profile']
# Reference values; summarize() flags measured values that differ from them by more than 1 point.
REFERENCE={'region_pooled_width':0.2337,'region_vs_conservative_percent':13.43,'region_vs_sharp_percent':8.93,
           'per_cell_gain_vs_sharp_percent':[1.32,3.03,1.92,7.71,12.46,12.57],
           'determinate_gain_vs_sharp_points':{4:8.67,5:10.75},'false_decisions':0,'joint_coverage':1.0}

def rng(*keys):return np.random.default_rng(np.random.SeedSequence([C['seed'],*map(int,keys)]))
def safe(v):return I.json_safe(v)
def write(p,v):p.write_text(json.dumps(safe(v),indent=2,allow_nan=False))

# The fixture generator of bounds/panel/run.py.
def fixture(n,family,fi,dominant=False,center=0,perturb='mixed'):
    rg=rng(10,family,fi);x=np.exp(rg.normal(0,.5,n))
    if dominant:x[0]*=20
    x*=12/x.sum();q=expit(center+rg.uniform(-.7,.7,n));a=1.2;beta=.2;f0=1.;K=(1-q)/q;M=a+x@q
    factors=np.ones(n)
    if perturb=='increase':factors[:]=2
    elif perturb=='sparse_increase':factors[[0,n-1]]=2
    elif perturb=='sparse_decrease':factors[[0,n-1]]=.5
    else:factors=np.where(np.arange(n)%2==0,2.,.5)
    xp=x*factors;fp,truth=physical(K,xp,M,beta)
    return dict(n=n,family=family,fixture=fi,x=x,xp=xp,q=q,a=a,beta=beta,f0=f0,K=K,M=M,truth=truth,r_true=fp)

class Store:
    """Resumable record store of one run; manifest.json holds the configuration it was written with."""
    def __init__(self,stage,pilot):
        self.stage=stage;self.pilot=pilot;self.start=time.monotonic();self.out=ROOT/'results'/f'{stage}_{"pilot" if pilot else "full"}'
        self.out.mkdir(parents=True,exist_ok=True)
        meta={'stage':stage,'pilot':pilot,'config':C,'region':{'tau':TAU,'rho':RHO,'k':2,'alpha':C['alpha']}}
        mp=self.out/'manifest.json'
        if mp.exists():
            old=json.loads(mp.read_text())
            if (old.get('config'),old.get('region'))!=(meta['config'],meta['region']):raise RuntimeError('configuration changed: refusing resume')
        else:write(mp,meta)
        self.file=self.out/'replicates.jsonl';self.rows=[];self.done=set();self.new=0
        if self.file.exists():
            for line in self.file.read_text().splitlines():
                r=json.loads(line);self.rows.append(r);self.done.add(r['id'])
    def savefixture(self,name,f):
        p=self.out/(name+'.json')
        if not p.exists():write(p,f)
    def record(self,key,fn):
        if key in self.done:return
        if time.monotonic()-self.start>C['wall_cap_seconds']:raise TimeoutError('CPU study invocation cap; resume remaining keys')
        t=time.perf_counter();c=time.process_time();r={'id':key,'status':'OK'}
        try:r['values']=fn()
        except Exception as e:r.update(status='FAILED',error=repr(e),traceback=traceback.format_exc(),values={})
        r.update(elapsed_s=time.perf_counter()-t,cpu_s=time.process_time()-c,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with self.file.open('a') as out:out.write(json.dumps(safe(r),allow_nan=False)+'\n');out.flush()
        self.rows.append(r);self.done.add(key);self.new+=1
        if self.new%250==0:print(self.stage,self.new,'new',round(time.monotonic()-self.start,2),'s',flush=True)
    def finish(self):
        result={'stage':self.stage,'pilot':self.pilot,'records':len(self.rows),'failed_records':sum(r['status']!='OK' for r in self.rows),'new_records':self.new,'record_cpu_s':sum(r['cpu_s'] for r in self.rows),'record_wall_s':sum(r['elapsed_s'] for r in self.rows),'invocation_wall_s':time.monotonic()-self.start,'peak_rss_kib':max([r['max_rss_kib'] for r in self.rows]or[0])}
        write(self.out/'completion.json',result);print(json.dumps(result),flush=True)

# metric() and timed() are those of bounds/panel/run.py; threshold_decisions applies the 1e-9 guard.
def metric(name,r,truth,elapsed=0):
    truth=np.asarray(truth);isempty=r['status']=='empty'
    if isempty:lo=hi=np.zeros(len(truth));cover=np.zeros(len(truth),dtype=bool)
    else:
        lo=np.array([t['lower'] for t in r['targets']]);hi=np.array([t['upper'] for t in r['targets']]);cover=(lo-1e-8<=truth)&(truth<=hi+1e-8)
    dec=R.threshold_decisions(r,C['thresholds']);lookup={t['target_index']:j for j,t in enumerate(r['targets'])};false=0;und=0
    for d in dec:
        y=truth[lookup[d['target_index']]];label=d['decision'];und+=label=='undetermined';false+=(label=='above' and y<d['threshold'])or(label=='below' and y>=d['threshold'])
    return dict(method=name,status=r['status'],lower=None if isempty else lo.tolist(),upper=None if isempty else hi.tolist(),joint_covered=bool(cover.all()),marginal_coverage=float(cover.mean()),width=float(np.mean(hi-lo)),width_nonempty=None if isempty else float(np.mean(hi-lo)),abstention=und/len(dec),false_decisions=int(false),decision_count=len(dec),elapsed_s=elapsed)

def timed(name,fn,truth):
    t=time.perf_counter();r=fn();return metric(name,r,truth,time.perf_counter()-t),r

def region_report(z,sig,x,xp,ab,ids,box):
    try:return G.response_bounds_region(z,sig,x,xp,ab,*box,ids)
    except (I.InfeasibleRegion,I.NumericalFailure) as e:return R.fallback(ids,e)

def study_region(st):
    nf=1 if st.pilot else C['fixtures'];nr=2 if st.pilot else C['replicates_B']
    for cell,d in enumerate(C['cells']):
        box=G.calibrate(d['n'],2,C['alpha'],tau=TAU,rho=RHO)
        for fi in range(nf):
            f=fixture(d['n'],d['family'],fi,d['dominant'],d['center'],d['perturb']);st.savefixture(f'fixture_{cell}_{fi}',f);q,x,xp=f['q'],f['x'],f['xp'];ids=[0,d['n']-1];truth=f['truth'][ids];ab=np.array(d['ab'])*x.sum();sig=d['sigma']
            starts=[d['ab'][0],math.sqrt(np.prod(d['ab'])),d['ab'][1]]
            for rep in range(nr):
                def work():
                    z=logit(q)+rng(30,d['family'],fi,rep).normal(size=d['n'])*sig;methods=[]
                    for name in ['conservative','sharp']:
                        m,_=timed(name,lambda name=name:R.report_response(z,sig,x,xp,ab,targets=ids,method=name),truth);methods.append(m)
                    m,_=timed('region',lambda:region_report(z,sig,x,xp,ab,ids,box),truth);methods.append(m)
                    t=time.perf_counter();fr=[constrained_extrema(z,sig,x,xp,ab,i,starts,cutoff=chi2.ppf(.975,1),maxiter=C['maxiter'],ftol=C['ftol']) for i in ids]
                    good=all(v['lower'] is not None and v['upper'] is not None and v['lower']<=v['upper']+1e-8 for v in fr)
                    rr=dict(status='interval',targets=[dict(target_index=i,lower=v['lower'],upper=v['upper']) for i,v in zip(ids,fr)]) if good else R.fallback(ids,'missing local optimizer endpoint')
                    m=metric('profile',rr,truth,time.perf_counter()-t);m['failed_starts']=sum(not a['success'] for v in fr for a in v['fits']);m['starts']=sum(len(v['fits']) for v in fr);methods.append(m)
                    return dict(cell=cell,fixture=fi,family=d['family'],replicate=rep,n=d['n'],sigma=sig,noise_namespace=[30,d['family'],fi,rep],z=z.tolist(),targets=ids,truth=truth.tolist(),region={'zT':box[0],'zO':box[1],'R':box[2]},methods=methods)
                st.record(f'{cell}:{fi}:{rep}',work)

def summarize(pilot):
    src=ROOT/'results'/f'region_{"pilot" if pilot else "full"}';out=ROOT/'results'/'summary'/('pilot' if pilot else '');out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in (src/'replicates.jsonl').read_text().splitlines()]
    failed=[r['id'] for r in rows if r['status']!='OK'];ok=[r['values'] for r in rows if r['status']=='OK']
    cells=sorted({v['cell'] for v in ok});by={}
    for v in ok:
        for m in v['methods']:by.setdefault((v['cell'],m['method']),[]).append(m)
    def stats(ms):
        return dict(records=len(ms),mean_width=float(np.mean([m['width'] for m in ms])),joint_coverage=float(np.mean([m['joint_covered'] for m in ms])),
                    marginal_coverage=float(np.mean([m['marginal_coverage'] for m in ms])),abstention=float(np.mean([m['abstention'] for m in ms])),
                    determinate_percent=100*(1-float(np.mean([m['abstention'] for m in ms]))),false_decisions=int(sum(m['false_decisions'] for m in ms)),
                    decisions=int(sum(m['decision_count'] for m in ms)),non_interval=int(sum(m['status']!='interval' for m in ms)),mean_wall_s=float(np.mean([m['elapsed_s'] for m in ms])))
    table=[dict(cell=c,n=C['cells'][c]['n'],sigma=C['cells'][c]['sigma'],method=a,**stats(by[(c,a)])) for c in cells for a in ARMS]
    pooled=[dict(cell='pooled',n='',sigma='',method=a,**stats([m for c in cells for m in by[(c,a)]])) for a in ARMS]
    with (out/'by_cell.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table+pooled)
    P={r['method']:r for r in pooled};T={(r['cell'],r['method']):r for r in table}
    gain=lambda a,b:100*(1-a/b)
    cmp=dict(region_pooled_width=P['region']['mean_width'],region_vs_conservative_percent=gain(P['region']['mean_width'],P['conservative']['mean_width']),
             region_vs_sharp_percent=gain(P['region']['mean_width'],P['sharp']['mean_width']),region_vs_profile_percent=gain(P['region']['mean_width'],P['profile']['mean_width']),
             per_cell_gain_vs_sharp_percent=[gain(T[(c,'region')]['mean_width'],T[(c,'sharp')]['mean_width']) for c in cells],
             per_cell_gain_vs_conservative_percent=[gain(T[(c,'region')]['mean_width'],T[(c,'conservative')]['mean_width']) for c in cells],
             determinate_gain_vs_sharp_points={c:T[(c,'region')]['determinate_percent']-T[(c,'sharp')]['determinate_percent'] for c in cells},
             determinate_gain_vs_conservative_points={c:T[(c,'region')]['determinate_percent']-T[(c,'conservative')]['determinate_percent'] for c in cells},
             false_decisions={a:P[a]['false_decisions'] for a in ARMS},joint_coverage={f'{c}:{a}':T[(c,a)]['joint_coverage'] for c in cells for a in ARMS})
    flags=[]
    if not pilot:
        for key in ['region_vs_conservative_percent','region_vs_sharp_percent']:
            if abs(cmp[key]-REFERENCE[key])>1:flags.append(f'{key}: measured {cmp[key]:.2f}, reference {REFERENCE[key]:.2f}')
        if abs(cmp['region_pooled_width']-REFERENCE['region_pooled_width'])>.01*REFERENCE['region_pooled_width']:flags.append(f"region_pooled_width: measured {cmp['region_pooled_width']:.4f}, reference {REFERENCE['region_pooled_width']:.4f}")
        for c,(got,ref) in enumerate(zip(cmp['per_cell_gain_vs_sharp_percent'],REFERENCE['per_cell_gain_vs_sharp_percent'])):
            if abs(got-ref)>1:flags.append(f'cell {c} gain vs sharp: measured {got:.2f}%, reference {ref:.2f}%')
        for c,ref in REFERENCE['determinate_gain_vs_sharp_points'].items():
            got=cmp['determinate_gain_vs_sharp_points'][c]
            if abs(got-ref)>1:flags.append(f'cell {c} determinate gain vs sharp: measured {got:+.2f} points, reference {ref:+.2f}')
        for a,v in cmp['false_decisions'].items():
            if a!='profile' and v!=REFERENCE['false_decisions']:flags.append(f'{a}: {v} false decisions, reference 0')
        for k,v in cmp['joint_coverage'].items():
            if k.split(':')[1]!='profile' and abs(v-REFERENCE['joint_coverage'])>.01:flags.append(f'cell {k} joint coverage {v:.3f}, reference 1.000')
    write(out/'comparison.json',dict(source=str(src.relative_to(REPO)),records=len(rows),failed_records=failed,measured=cmp,reference=None if pilot else REFERENCE,flags=flags))
    print(f"\n{'cell':>6} {'n':>3} {'sig':>5} "+' '.join(f'{a:>12}' for a in ARMS)+f" {'vs sharp':>9} {'vs cons':>8} {'det+ vs sharp':>13}")
    for c in cells:
        print(f"{c:>6} {C['cells'][c]['n']:>3} {C['cells'][c]['sigma']:>5} "+' '.join(f"{T[(c,a)]['mean_width']:12.4f}" for a in ARMS)+f" {cmp['per_cell_gain_vs_sharp_percent'][c]:8.2f}% {cmp['per_cell_gain_vs_conservative_percent'][c]:7.2f}% {cmp['determinate_gain_vs_sharp_points'][c]:+12.2f}")
    print(f"{'pooled':>6} {'':>3} {'':>5} "+' '.join(f"{P[a]['mean_width']:12.4f}" for a in ARMS)+f" {cmp['region_vs_sharp_percent']:8.2f}% {cmp['region_vs_conservative_percent']:7.2f}%")
    print('\njoint coverage  '+'  '.join(f"{a} {min(T[(c,a)]['joint_coverage'] for c in cells):.3f}-{max(T[(c,a)]['joint_coverage'] for c in cells):.3f}" for a in ARMS))
    print('false decisions '+'  '.join(f"{a} {P[a]['false_decisions']}/{P[a]['decisions']}" for a in ARMS))
    print('determinate %   '+'  '.join(f"{a} {P[a]['determinate_percent']:.2f}" for a in ARMS))
    print(f'failed records {len(failed)}; non-interval reports '+'  '.join(f"{a} {P[a]['non_interval']}" for a in ARMS))
    print('\nFLAGS (>1 point from reference):' if flags else '\nNo disagreements above 1 point with the reference values.' if not pilot else '')
    for f in flags:print('  - '+f)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument('stage',choices=['run','summarize']);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.stage=='run':st=Store('region',a.pilot);study_region(st);st.finish()
    summarize(a.pilot)
if __name__=='__main__':main()

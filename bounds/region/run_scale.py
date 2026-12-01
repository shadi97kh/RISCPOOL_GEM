#!/usr/bin/env python
"""Cell 4 of the matched panel with only the external scale interval a/S varied.

The profile arm constrains ||e||^2 <= chi2_1(.975) on the whole n-vector, so its
joint source coverage is P(chi2_n <= chi2_1(.975)), far below 1 - alpha for
n > 1. On the panel, a/S in [1e-4, 100] lets nonidentification of the scale
dominate the sampling term; narrowing a/S removes that cover.

Every scale range uses the same fixtures and noise draws, rng(10, family, fi)
and rng(30, family, fi, rep), so the ranges are paired with each other and with
cell 4 of bounds/region/results/region_full.

    python3 bounds/region/run_scale.py run [--pilot]
    python3 bounds/region/run_scale.py summarize [--pilot]

run appends to results/scale_full/replicates.jsonl (--pilot: results/scale_pilot)
and then summarizes. summarize writes scale_by_range.csv and
scale_comparison.json into results/summary (--pilot: results/summary/pilot).
"""
import argparse,csv,json,math,resource,time,traceback
from pathlib import Path
import numpy as np
from scipy.special import logit
from scipy.stats import chi2
from run_region import C,REPO,ROOT,TAU,RHO,G,R,I,constrained_extrema,fixture,metric,region_report,rng,safe,timed,write
from experiments import wilson

CELL=4
SCALES=[[1e-4,100],[0.05,0.2],[0.09,0.11],[0.1,0.1]]
ARMS=['sharp','region','profile']
CUTOFF=chi2.ppf(.975,1)
# Reference values, printed beside the measured ones.
REFERENCE={'[0.1, 0.1]':{'sharp':dict(width=.3717,coverage=1.,false=0),'region':dict(width=.3099,coverage=.999,false=1),
                         'profile':dict(width=.2092,coverage=.933,wilson=[.917,.946],false=9)},
           'profile_coverage_trend':[1.,.98,.92,.933]}

class Store:
    """Resumable record store of one run; manifest.json holds the configuration it was written with."""
    def __init__(self,stage,pilot):
        self.stage=stage;self.pilot=pilot;self.start=time.monotonic();self.out=ROOT/'results'/f'{stage}_{"pilot" if pilot else "full"}'
        self.out.mkdir(parents=True,exist_ok=True)
        meta={'stage':stage,'pilot':pilot,'config':C,'cell':CELL,'scales':SCALES,'region':{'tau':TAU,'rho':RHO,'k':2,'alpha':C['alpha']}}
        mp=self.out/'manifest.json'
        if mp.exists():
            old=json.loads(mp.read_text())
            if any(old.get(k)!=meta[k] for k in ('config','cell','scales','region')):raise RuntimeError('configuration changed: refusing resume')
        else:write(mp,meta)
        self.file=self.out/'replicates.jsonl';self.rows=[];self.done=set();self.new=0
        if self.file.exists():
            for line in self.file.read_text().splitlines():
                r=json.loads(line);self.rows.append(r);self.done.add(r['id'])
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

def study_scale(st):
    nf=1 if st.pilot else C['fixtures'];nr=2 if st.pilot else C['replicates_B'];d=C['cells'][CELL]
    box=G.calibrate(d['n'],2,C['alpha'],tau=TAU,rho=RHO)
    for s,(a0,a1) in enumerate(SCALES):
        for fi in range(nf):
            f=fixture(d['n'],d['family'],fi,d['dominant'],d['center'],d['perturb']);q,x,xp=f['q'],f['x'],f['xp'];ids=[0,d['n']-1];truth=f['truth'][ids];ab=np.array([a0,a1])*x.sum();sig=d['sigma']
            starts=[a0,math.sqrt(a0*a1),a1]
            for rep in range(nr):
                def work():
                    z=logit(q)+rng(30,d['family'],fi,rep).normal(size=d['n'])*sig;methods=[]
                    m,_=timed('sharp',lambda:R.report_response(z,sig,x,xp,ab,targets=ids,method='sharp'),truth);methods.append(m)
                    m,_=timed('region',lambda:region_report(z,sig,x,xp,ab,ids,box),truth);methods.append(m)
                    t=time.perf_counter();fr=[constrained_extrema(z,sig,x,xp,ab,i,starts,cutoff=CUTOFF,maxiter=C['maxiter'],ftol=C['ftol']) for i in ids]
                    good=all(v['lower'] is not None and v['upper'] is not None and v['lower']<=v['upper']+1e-8 for v in fr)
                    rr=dict(status='interval',targets=[dict(target_index=i,lower=v['lower'],upper=v['upper']) for i,v in zip(ids,fr)]) if good else R.fallback(ids,'missing local optimizer endpoint')
                    m=metric('profile',rr,truth,time.perf_counter()-t);m['failed_starts']=sum(not a['success'] for v in fr for a in v['fits']);m['starts']=sum(len(v['fits']) for v in fr);methods.append(m)
                    return dict(cell=CELL,scale=[a0,a1],fixture=fi,family=d['family'],replicate=rep,n=d['n'],sigma=sig,noise_namespace=[30,d['family'],fi,rep],z=z.tolist(),targets=ids,truth=truth.tolist(),methods=methods)
                st.record(f'{s}:{fi}:{rep}',work)

def summarize(pilot):
    src=ROOT/'results'/f'scale_{"pilot" if pilot else "full"}';out=ROOT/'results'/'summary'/('pilot' if pilot else '');out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in (src/'replicates.jsonl').read_text().splitlines()]
    failed=[r['id'] for r in rows if r['status']!='OK'];by={}
    for r in rows:
        if r['status']!='OK':continue
        v=r['values']
        for m in v['methods']:by.setdefault((str(v['scale']),m['method']),[]).append(m)
    n=C['cells'][CELL]['n'];src_cov=float(chi2.cdf(CUTOFF,n));table=[]
    for a0,a1 in SCALES:
        for a in ARMS:
            ms=by[(str([a0,a1]),a)];k=sum(m['joint_covered'] for m in ms)
            table.append(dict(scale_low=a0,scale_high=a1,method=a,records=len(ms),joint_covered=k,joint_coverage=k/len(ms),wilson_low=wilson(k,len(ms))[0],wilson_high=wilson(k,len(ms))[1],
                              mean_width=float(np.mean([m['width'] for m in ms])),abstention=float(np.mean([m['abstention'] for m in ms])),
                              false_decisions=int(sum(m['false_decisions'] for m in ms)),decisions=int(sum(m['decision_count'] for m in ms)),
                              records_with_false=int(sum(m['false_decisions']>0 for m in ms)),non_interval=int(sum(m['status']!='interval' for m in ms)),
                              mean_wall_s=float(np.mean([m['elapsed_s'] for m in ms]))))
    with (out/'scale_by_range.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    trend=[r['joint_coverage'] for r in table if r['method']=='profile']
    write(out/'scale_comparison.json',dict(source=str(src.relative_to(REPO)),cell=CELL,n=n,records=len(rows),failed_records=failed,
          profile_ball=dict(cutoff=float(CUTOFF),radius=math.sqrt(CUTOFF),joint_source_coverage={m:float(chi2.cdf(CUTOFF,m)) for m in (3,12,30)}),
          profile_coverage_trend=trend,profile_trend_monotone=bool(all(b<=a for a,b in zip(trend,trend[1:]))),table=table,reference=None if pilot else REFERENCE))
    print(f'\nProfile constraint ||e||^2 <= chi2_1(.975) = {CUTOFF:.3f} (radius {math.sqrt(CUTOFF):.3f} on the whole n-vector)')
    print('  joint source coverage P(chi2_n <= %.3f): '%CUTOFF+', '.join(f'n={m} {chi2.cdf(CUTOFF,m):.3g}' for m in (3,12,30))+f'  -> cell {CELL} has n={n}: {src_cov:.4f}')
    print(f"\n{'a/S':>14} {'arm':>8} {'records':>7} {'coverage':>8} {'Wilson 95%':>16} {'width':>7} {'abstain':>7} {'false':>9} {'nonint':>6}")
    for r in table:
        print(f"{'[%g, %g]'%(r['scale_low'],r['scale_high']):>14} {r['method']:>8} {r['records']:>7} {r['joint_coverage']:8.3f} [{r['wilson_low']:.3f}, {r['wilson_high']:.3f}] {r['mean_width']:7.4f} {r['abstention']:7.3f} {r['false_decisions']:>4}/{r['decisions']:<4} {r['non_interval']:>6}")
    print('\nprofile coverage across ranges: '+', '.join(f'{c:.3f}' for c in trend)+('  (monotone non-increasing)' if all(b<=a for a,b in zip(trend,trend[1:])) else '  (NOT monotone)'))
    if not pilot:
        print('reference trend:                '+', '.join(f'{c:.3f}' for c in REFERENCE['profile_coverage_trend']))
        ref=REFERENCE['[0.1, 0.1]'];last={r['method']:r for r in table if r['scale_low']==.1 and r['scale_high']==.1}
        print('\nat a/S = [0.1, 0.1]        measured                          reference')
        for a in ARMS:
            m=last[a];rr=ref[a]
            print(f"  {a:>8}  width {m['mean_width']:.4f} cov {m['joint_coverage']:.3f} false {m['false_decisions']:<3}  |  width {rr['width']:.4f} cov {rr['coverage']:.3f} false {rr['false']}"+(f"  Wilson [{rr['wilson'][0]:.3f}, {rr['wilson'][1]:.3f}]" if 'wilson' in rr else ''))
    print(f'failed records {len(failed)}')

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument('stage',choices=['run','summarize']);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.stage=='run':st=Store('scale',a.pilot);study_scale(st);st.finish()
    summarize(a.pilot)
if __name__=='__main__':main()

#!/usr/bin/env python
"""Generic same-box optimization with the log-shift bounded by conservation.

The generic_box arm of the matched panel (bounds/panel/run.py, stage B) bounds
tau = log r to [-40, 40]. This run bounds it to an outer range implied by the
scale interval and the conservation law alone:
since 0 <= T_r(q) <= rq/(1-q) for r >= 0, every feasible shift satisfies

    r <= 1 + x'u / a_L,
    r >= min_{a in {a_L, a_U}} (a + x'l) / (a + sum_j x'_j u_j/(1-u_j)).

It does not use the sharp construction it is compared against. Each record runs
both the [-40, 40] guard (a control that must reproduce the panel's saved
generic_box starts) and the conservation bound, on the n=3 cells, 5 fixtures x
200 replicates, with the panel's seeding, starts, tolerances and acceptance rule.

    python3 bounds/region/run_generic_tau.py run [--pilot]
    python3 bounds/region/run_generic_tau.py summarize [--pilot]

run appends to results/generic_tau_full/replicates.jsonl (--pilot:
results/generic_tau_pilot) and then summarizes. summarize writes generic_tau.json
into results/summary (--pilot: results/summary/pilot); it compares the control
with bounds/panel/results/B_full/replicates.jsonl when that file is present.
"""
import argparse,csv,json,math,time,traceback
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from run_region import C,REPO,ROOT,I,R,fixture,rng,safe,write

GUARDS=['tau40','conservation']

def tau_bounds(l,u,x,xp,ab):
    """Outer log-shift range implied by the scale interval and conservation."""
    r_hi=1+float(x@u)/ab[0]
    D=float(np.sum(xp*u/(1-u)));N=float(x@l)
    r_lo=min((a+N)/(a+D) for a in ab)
    if not 0<r_lo<=1<=r_hi:raise RuntimeError('unexpected shift range')
    return math.log(r_lo),math.log(r_hi)

# constrained_extrema from bounds/experiments.py with the box (generic)
# branch only and the tau bound passed in; otherwise unchanged.
def generic_extrema(z,sigma,x,xp,ab,target,starts,ql,qu,tau,maxiter=300,ftol=1e-10):
    n=len(x);S=x.sum();records=[];bounds=list(zip((logit(ql)-z)/sigma,(logit(qu)-z)/sigma))
    bounds += [(math.log(ab[0]/S),math.log(ab[1]/S)),tuple(tau)]
    def unpack(t):return expit(z+sigma*t[:n]),S*math.exp(t[n]),math.exp(t[n+1])
    def equality(t):
        q,a,r=unpack(t);return (a*(r-1)+np.dot(xp,I.transport(q,r))-np.dot(x,q))/S
    def eqjac(t):
        q,a,r=unpack(t);d=1+(r-1)*q;u=q*(1-q)/d**2;v=r/d**2
        return np.r_[(xp*v-x)*q*(1-q)*sigma/S,a*(r-1)/S,(a+xp@u)*r/S]
    constraints=[{'type':'eq','fun':equality,'jac':eqjac}]
    endpoints=[]
    for sign in [1,-1]:
        vals=[]
        for ar in starts:
            a=ar*S;r=I.solve_shift(expit(z),x,xp,a)['r'];t0=np.r_[np.zeros(n),math.log(ar),math.log(r)]
            if not tau[0]<=math.log(r)<=tau[1]:raise RuntimeError('start outside tau bound')
            def obj(t):
                q,a,r=unpack(t);return sign*float(I.transport(q[target],r))
            def jac(t):
                q,a,r=unpack(t);d=1+(r-1)*q[target];j=np.zeros(n+2);j[target]=sign*r/d**2*q[target]*(1-q[target])*sigma;j[-1]=sign*q[target]*(1-q[target])/d**2*r;return j
            fit=minimize(obj,t0,jac=jac,bounds=bounds,constraints=constraints,method='SLSQP',options={'maxiter':maxiter,'ftol':ftol})
            eq=abs(equality(fit.x))
            good=bool(fit.success and eq<1e-8)
            records.append({'side':'lower' if sign==1 else 'upper','start_a_ratio':ar,'success':good,'solver_success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit),'equality_residual':eq,'response':float(sign*fit.fun),'logr':float(fit.x[-1])})
            if good:vals.append(float(sign*fit.fun))
        endpoints.append((min(vals) if sign==1 else max(vals)) if vals else None)
    return {'lower':endpoints[0],'upper':endpoints[1],'fits':records,'tau_bounds':list(tau)}

def run(pilot):
    out=ROOT/'results'/f'generic_tau_{"pilot" if pilot else "full"}';out.mkdir(parents=True,exist_ok=True)
    meta={'config':C}
    mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text()).get('config')!=C:raise RuntimeError('configuration changed: refusing resume')
    if not mp.exists():write(mp,meta)
    f_out=out/'replicates.jsonl';done={json.loads(l)['id'] for l in f_out.read_text().splitlines()} if f_out.exists() else set()
    nf=1 if pilot else C['fixtures'];nr=2 if pilot else C['replicates_B'];t0=time.monotonic();new=0
    for cell,d in enumerate(C['cells']):
        if d['n']!=3:continue
        for fi in range(nf):
            f=fixture(d['n'],d['family'],fi,d['dominant'],d['center'],d['perturb']);q,x,xp=f['q'],f['x'],f['xp'];ids=[0,d['n']-1];ab=np.array(d['ab'])*x.sum();sig=d['sigma']
            starts=[d['ab'][0],math.sqrt(np.prod(d['ab'])),d['ab'][1]]
            for rep in range(nr):
                key=f'{cell}:{fi}:{rep}'
                if key in done:continue
                rec={'id':key,'status':'OK'};t=time.perf_counter()
                try:
                    z=logit(q)+rng(30,d['family'],fi,rep).normal(size=d['n'])*sig
                    ci=I.simultaneous_logit_intervals(z,sig);l,u=np.array(ci['lower']),np.array(ci['upper'])
                    sharp=R.report_response(z,sig,x,xp,ab,targets=ids,method='sharp')
                    taus={'tau40':(-40.,40.),'conservation':tau_bounds(l,u,x,xp,ab)}
                    arms={g:[generic_extrema(z,sig,x,xp,ab,i,starts,l,u,taus[g],maxiter=C['maxiter'],ftol=C['ftol']) for i in ids] for g in GUARDS}
                    rec['values']=dict(cell=cell,fixture=fi,replicate=rep,z=z.tolist(),targets=ids,truth=f['truth'][ids].tolist(),
                                       sharp=[[t['lower'],t['upper']] for t in sharp['targets']],arms=arms)
                except Exception as e:rec.update(status='FAILED',error=repr(e),traceback=traceback.format_exc())
                rec['elapsed_s']=time.perf_counter()-t
                with f_out.open('a') as fh:fh.write(json.dumps(safe(rec),allow_nan=False)+'\n')
                new+=1
                if new%250==0:print('generic_tau',new,'new',round(time.monotonic()-t0,1),'s',flush=True)
    write(out/'completion.json',{'new_records':new,'invocation_wall_s':time.monotonic()-t0})

def summarize(pilot):
    src=ROOT/'results'/f'generic_tau_{"pilot" if pilot else "full"}'
    rows=[json.loads(l) for l in (src/'replicates.jsonl').read_text().splitlines()]
    bad=[r['id'] for r in rows if r['status']!='OK']
    if bad:raise SystemExit(f'failed records: {bad[:5]}')
    # The tau40 control must reproduce the generic_box starts saved by the panel's stage B exactly.
    panel=REPO/'bounds/panel/results/B_full/replicates.jsonl';saved={}
    if panel.exists():
        with panel.open() as fh:
            for line in fh:
                r=json.loads(line);v=r['values']
                if 'generic_box' in v['optimizer_results']:saved[r['id']]=v['optimizer_results']['generic_box']
    else:print('bounds/panel/results/B_full/replicates.jsonl not found: the control is not compared with the panel')
    summary={}
    for g in GUARDS:
        starts=fails=0;msgs={};err=0.;tau_hit=0;ends=[]
        for r in rows:
            v=r['values']
            for k,res in enumerate(v['arms'][g]):
                for fit in res['fits']:
                    starts+=1;fails+=not fit['success'];tau_hit+=min(abs(fit['logr']-res['tau_bounds'][0]),abs(fit['logr']-res['tau_bounds'][1]))<1e-6
                    if not fit['success']:msgs[fit['message']]=msgs.get(fit['message'],0)+1
                if res['lower'] is not None and res['upper'] is not None:
                    err=max(err,abs(res['lower']-v['sharp'][k][0]),abs(res['upper']-v['sharp'][k][1]))
                ends.append(res['tau_bounds'])
        summary[g]=dict(starts=starts,failed_starts=fails,failure_messages=msgs,fits_ending_on_tau_bound=tau_hit,
                        max_endpoint_error_vs_sharp=err,tau_range_min=min(b[0] for b in ends),tau_range_max=max(b[1] for b in ends))
    match=0;compared=0
    for r in rows:
        if r['id'] not in saved:continue
        for a,b in zip(r['values']['arms']['tau40'],saved[r['id']]):
            for fa,fb in zip(a['fits'],b['fits']):
                compared+=1;match+=(fa['success']==fb['success'] and abs(fa['response']-fb['response'])<=1e-12)
    summary['tau40_reproduces_panel']=dict(starts_compared=compared,identical=match)
    out=ROOT/'results'/'summary'/('pilot' if pilot else '');out.mkdir(parents=True,exist_ok=True)
    write(out/'generic_tau.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument('stage',choices=['run','summarize']);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.stage=='run':run(a.pilot)
    summarize(a.pilot)

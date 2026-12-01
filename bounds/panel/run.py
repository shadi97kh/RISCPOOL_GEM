#!/usr/bin/env python
"""The matched six-condition panel and its companion studies.

    python3 bounds/panel/run.py {A,B,C,refusal,runtime,global} [--pilot]

A        noisy-source calibration panel: no calibration, split source budget,
         noisy calibration and an exact-source oracle
B        matched panel (the six cells of configs/panel.json): conservative and
         sharp bounds, a local profile-likelihood projection, a generic
         same-box optimizer on the n=3 cells, uncertainty budgets and point
         predictions at fixed scales
C        sensitivity to changed affinities, background, an omitted competitor
         and loading drift
refusal  failure cases of the reporting rule
runtime  timing by number of competitors and requested targets
global   differential-evolution reference for the profile endpoints of the n=3 cells

Each stage appends one JSON line per record to results/<stage>_full/replicates.jsonl
and resumes when the command is repeated. --pilot runs a reduced version of the
stage (for A, B and C: one system, two replicates) into results/<stage>_pilot.
"""
import argparse,json,math,os,resource,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.stats import chi2
from scipy.optimize import differential_evolution
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
sys.path[:0]=[str(REPO/'src'),str(ROOT.parent)]
from riscpool import identification as I
from riscpool import identification_reporting as R
from experiments import physical,constrained_extrema,wilson
C=json.loads((ROOT/'configs/panel.json').read_text())

def rng(*keys):return np.random.default_rng(np.random.SeedSequence([C['seed'],*map(int,keys)]))
def safe(v):return I.json_safe(v)
def write(p,v):p.write_text(json.dumps(safe(v),indent=2,allow_nan=False))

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
    """Resumable record store of one stage; manifest.json holds the configuration it was written with."""
    def __init__(self,stage,pilot):
        self.stage=stage;self.pilot=pilot;self.start=time.monotonic();self.out=ROOT/'results'/f'{stage}_{"pilot" if pilot else "full"}'
        self.out.mkdir(parents=True,exist_ok=True)
        meta={'stage':stage,'pilot':pilot,'config':C}
        mp=self.out/'manifest.json'
        if mp.exists():
            old=json.loads(mp.read_text())
            if old.get('config')!=C:raise RuntimeError('configuration changed: refusing resume')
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
        if self.new%100==0:print(self.stage,self.new,'new',round(time.monotonic()-self.start,2),'s',flush=True)
    def finish(self):
        result={'stage':self.stage,'pilot':self.pilot,'records':len(self.rows),'failed_records':sum(r['status']!='OK' for r in self.rows),'new_records':self.new,'record_cpu_s':sum(r['cpu_s'] for r in self.rows),'record_wall_s':sum(r['elapsed_s'] for r in self.rows),'invocation_wall_s':time.monotonic()-self.start,'peak_rss_kib':max([r['max_rss_kib'] for r in self.rows]or[0])}
        write(self.out/'completion.json',result);print(json.dumps(result),flush=True)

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

def oracle_cal(q,x,xc,xp,ab,target,zcal,sigma,ids):
    cc=I.simultaneous_logit_intervals([zcal],sigma,.05);cal=I.calibrate_interval(q,x,xc,target,[cc['lower'][0],cc['upper'][0]])
    if cal['status']=='empty':return R.empty(ids,'exact-source calibration incompatibility'),cal
    lo=max(ab[0],cal['lower']);hi=min(ab[1],cal['upper'])
    if lo>hi:return R.empty(ids,'exact-source external-scale incompatibility'),cal
    return R.report_box(q,q,x,xp,[lo,hi],targets=ids),cal

def study_a(st):
    nf=1 if st.pilot else C['fixtures'];nr=2 if st.pilot else C['replicates_A'];ids=[0,3,7]
    for fi in range(nf):
        f=fixture(10,100,fi);st.savefixture(f'fixture_{fi}',f);q,x,xp=f['q'],f['x'],f['xp'];ab=np.array([1e-4,100])*x.sum();target=ids[fi%3];truth=f['truth'][ids]
        for si,sig in enumerate(C['sigmas_A']):
            for rep in range(nr):
                z=logit(q)+rng(20,fi,rep).normal(size=10)*sig;ec=float(rng(21,fi,rep).normal())*sig
                base={}
                for name,alpha in [('no_calibration',.05),('source_split_budget',.025)]:base[name]=timed(name,lambda alpha=alpha:R.report_response(z,sig,x,xp,ab,targets=ids,alpha=alpha),truth)[0]
                for pattern in ['broad','sparse']:
                    for factor in C['cal_factors']:
                        xc=x.copy();xc*=factor if pattern=='broad' else 1
                        if pattern=='sparse':xc[[target,(target+1)%10]]*=factor
                        _,ctruth=physical(f['K'],xc,f['M'],f['beta']);zc=float(logit(ctruth[target])+ec)
                        def work():
                            m,res=timed('noisy_calibration',lambda:R.report_calibrated(z,sig,zc,sig,x,xc,xp,ab,target,ids),truth)
                            t=time.perf_counter();ore,ocal=oracle_cal(q,x,xc,xp,ab,target,zc,sig,ids);om=metric('exact_source_oracle',ore,truth,time.perf_counter()-t)
                            return dict(fixture=fi,replicate=rep,noise_namespace=[20,fi,rep],sigma=sig,factor=factor,pattern=pattern,cal_target=target,targets=ids,z=z.tolist(),z_cal=zc,cal_truth=float(ctruth[target]),truth=truth.tolist(),methods=[*base.values(),m,om],calibration=res.get('calibration'),oracle_scale=ocal,a_bounds=ab.tolist(),true_a=f['a'])
                        st.record(f'{fi}:{si}:{rep}:{pattern}:{factor}',work)

def study_b(st):
    nf=1 if st.pilot else C['fixtures'];nr=2 if st.pilot else C['replicates_B']
    for cell,d in enumerate(C['cells']):
        for fi in range(nf):
            f=fixture(d['n'],d['family'],fi,d['dominant'],d['center'],d['perturb']);st.savefixture(f'fixture_{cell}_{fi}',f);q,x,xp=f['q'],f['x'],f['xp'];ids=[0,d['n']-1];truth=f['truth'][ids];ab=np.array(d['ab'])*x.sum();sig=d['sigma']
            starts=[d['ab'][0],math.sqrt(np.prod(d['ab'])),d['ab'][1]]
            for rep in range(nr):
                def work():
                    z=logit(q)+rng(30,d['family'],fi,rep).normal(size=d['n'])*sig;methods=[]
                    for name in ['conservative','sharp']:
                        m,r=timed(name,lambda name=name:R.report_response(z,sig,x,xp,ab,targets=ids,method=name),truth);methods.append(m)
                    ci=I.simultaneous_logit_intervals(z,sig);l,u=np.array(ci['lower']),np.array(ci['upper']);fits={}
                    for name in ['profile']+(['generic_box'] if d['n']==3 else []):
                        t=time.perf_counter();fr=[constrained_extrema(z,sig,x,xp,ab,i,starts,cutoff=chi2.ppf(.975,1) if name=='profile' else None,ql=l,qu=u,maxiter=C['maxiter'],ftol=C['ftol']) for i in ids]
                        good=all(v['lower'] is not None and v['upper'] is not None and v['lower']<=v['upper']+1e-8 for v in fr)
                        rr=dict(status='interval',targets=[dict(target_index=i,lower=v['lower'],upper=v['upper']) for i,v in zip(ids,fr)]) if good else R.fallback(ids,'missing local optimizer endpoint')
                        m=metric(name,rr,truth,time.perf_counter()-t);m['failed_starts']=sum(not a['success'] for v in fr for a in v['fits']);m['starts']=sum(len(v['fits']) for v in fr);methods.append(m);fits[name]=fr
                        if name=='generic_box' and good:
                            sh=methods[1];m['max_endpoint_error']=float(max(np.max(np.abs(np.array(m['lower'])-sh['lower'])),np.max(np.abs(np.array(m['upper'])-sh['upper']))))
                    budget=[]
                    for name,ql,qu,aa in [('exact_q_known_a',q,q,[f['a'],f['a']]),('exact_q_bounded_a',q,q,ab),('noisy_q_known_a',l,u,[f['a'],f['a']])]:
                        m,_=timed(name,lambda:R.report_box(ql,qu,x,xp,aa,targets=ids),truth);budget.append(m)
                    pred=[]
                    for ar in [.01,.1,1]:
                        pp=np.asarray(I.solve_shift(expit(z),x,xp,ar*x.sum())['response'])[ids];pred.append(dict(a_ratio=ar,prediction=pp.tolist(),mse=float(np.mean((pp-truth)**2))))
                    return dict(cell=cell,fixture=fi,family=d['family'],replicate=rep,n=d['n'],sigma=sig,noise_namespace=[30,d['family'],fi,rep],z=z.tolist(),targets=ids,truth=truth.tolist(),methods=methods,budget=budget,point_fits=pred,optimizer_results=fits)
                st.record(f'{cell}:{fi}:{rep}',work)

def study_c(st):
    nf=1 if st.pilot else 5;nr=2 if st.pilot else C['replicates_C'];ids=[0,3,7]
    for fi in range(nf):
        f=fixture(12,200,fi);st.savefixture(f'fixture_{fi}',f);x,xp,q=f['x'],f['xp'],f['q'];S=x.sum();ab=np.array([1e-4,100])*S;variants=[]
        for typ in ['affinity_global','affinity_subset']:
            for fac in [1,1.05,1.1,1.25,1.5,2]:
                K=f['K'].copy();K*=fac if typ=='affinity_global' else 1
                if typ=='affinity_subset':K[[0,3,7]]*=fac
                _,truth=physical(K,xp,f['M'],f['beta']);variants.append(dict(kind=typ,severity=fac,truth=truth[ids],in_model=fac==1,drift=0))
        for typ in ['background','omitted']:
            for sev in [0,.01,.05,.1,.25,.5]:
                if typ=='background':_,truth=physical(f['K'],xp,f['M'],f['beta']+sev*f['M'])
                else:
                    xe=sev*S;_,tt=physical(np.r_[f['K'],.5],np.r_[xp,2*xe],f['M']+xe/1.5,f['beta']);truth=tt[:-1]
                variants.append(dict(kind=typ,severity=sev,truth=truth[ids],in_model=sev==0,drift=0))
        for sev in [-.2,-.1,-.05,0,.05,.1,.2]:
            delta=sev*f['M'];_,truth=physical(f['K'],xp,f['M']+delta,f['beta']);variants.append(dict(kind='loading',severity=sev,truth=truth[ids],drift=delta))
        for rep in range(nr):
            def work():
                z=logit(q)+rng(40,fi,rep).normal(size=12)*.2;outputs=[]
                rr={}
                for dr in [0,.01]:
                    t=time.perf_counter();res=R.report_response(z,.2,x,xp,ab,[-dr*S,dr*S],ids);rr[dr]=(res,time.perf_counter()-t)
                for v in variants:
                    for dr in ([0,.01] if v['kind']=='loading' else [0]):
                        res,sec=rr[dr];outputs.append({**v,'in_model':bool(abs(v['drift'])<=dr*S+1e-12) if v['kind']=='loading' else v['in_model'],'declared_drift_ratio':dr,**metric('sharp_reporting',res,v['truth'],sec)})
                return dict(fixture=fi,replicate=rep,z=z.tolist(),noise_namespace=[40,fi,rep],variants=outputs)
            st.record(f'{fi}:{rep}',work)

def study_refusal(st):
    cases=[('ordinary',-2,.2,0),('low_occupancy',-12,.2,-.001),('extreme_low',-800,.2,0),('extreme_high',800,.2,0),('negative_drift',-2,.5,-.12),('near_boundary',-2,.2,-.075)]
    nr=2 if st.pilot else 200
    for case,center,sig,dl in cases:
        for rep in range(nr):
            def work():
                x=np.full(3,4.);xp=x*2;ab=[.0012,1200];z=center+rng(50,rep).normal(size=3)*sig
                if abs(center)<700:
                    q=expit(np.full(3,center));K=(1-q)/q;_,truth=physical(K,xp,1.2+x@q,.2)
                else:
                    import mpmath as mp
                    with mp.workdps(400):
                        q=1/(1+mp.exp(-center));K=(1-q)/q;M=mp.mpf('1.2')+12*q
                        lo=mp.mpf(0);hi=M/mp.mpf('1.2')
                        for _ in range(1400):
                            mid=(lo+hi)/2
                            if mp.mpf('1.2')*mid+24*mid/(K+mid)<M:lo=mid
                            else:hi=mid
                        truth=np.full(3,float(mid/(K+mid)))
                m,r=timed('reporting',lambda:R.report_response(z,sig,x,xp,ab,[dl*12,0],targets=[0,1,2]),truth)
                return dict(case=case,replicate=rep,logit_mean=center,sigma=sig,z=z.tolist(),truth=truth.tolist(),true_delta=0,a_bounds=ab,delta_bounds=[dl*12,0],reason=r.get('reason'),**m)
            st.record(f'{case}:{rep}',work)

def study_runtime(st):
    for n in [10,100,1000]:
        f=fixture(n,300,n);q,x,xp=f['q'],f['x'],f['xp'];ci=I.simultaneous_logit_intervals(logit(q),.2);ab=[.0012,1200]
        for k in [0,1,5,n]:
            for rep in range(1 if st.pilot else C['runtime_repeats']):
                def work():
                    t=time.perf_counter()
                    r=I.shift_bounds_box(ci['lower'],ci['upper'],x,xp,ab) if k==0 else I.response_bounds_box(ci['lower'],ci['upper'],x,xp,ab,targets=list(range(k)))
                    return dict(n=n,k=k,replicate=rep,elapsed_s=time.perf_counter()-t)
                st.record(f'{n}:{k}:{rep}',work)

def study_global(st):
    for cell in [0,1,2]:
        d=C['cells'][cell];f=fixture(d['n'],d['family'],0,d['dominant'],d['center'],d['perturb']);x,xp,q=f['x'],f['xp'],f['q'];sig=d['sigma'];z=logit(q)+rng(30,d['family'],0,0).normal(size=3)*sig;cut=chi2.ppf(.975,1);ab=np.array(d['ab'])*x.sum()
        for target in [0,2]:
            for sign in [1,-1]:
                def work():
                    def obj(v):
                        e=math.sqrt(cut)*v[:3]/max(1.,np.linalg.norm(v[:3]));qq=expit(z+sig*e);a=x.sum()*math.exp(v[3]);K=a*(1-qq)/qq;M=a+x@qq
                        return sign*physical(K,xp,M,0)[1][target]
                    fit=differential_evolution(obj,[(-1,1)]*3+[(math.log(d['ab'][0]),math.log(d['ab'][1]))],rng=rng(60,cell,target,sign+1),popsize=10,maxiter=20 if st.pilot else 150,tol=1e-8,polish=True,workers=1)
                    return dict(cell=cell,fixture=0,replicate=0,target=target,side='lower' if sign==1 else 'upper',response=float(sign*fit.fun),success=bool(fit.success),message=str(fit.message),evaluations=fit.nfev,iterations=fit.nit,parameters=fit.x.tolist(),global_certificate=False)
                st.record(f'{cell}:{target}:{sign}',work)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);p.add_argument('stage',choices=['A','B','C','refusal','runtime','global']);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    st=Store(a.stage,a.pilot);globals()['study_'+a.stage.lower()](st);st.finish()
if __name__=='__main__':main()

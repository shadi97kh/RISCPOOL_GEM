"""The 36-scenario simulation study and its companion runs.

simulate     the scenarios of a configuration (configs/core.json: 36 scenarios)
calibration  exact-source calibration of one target
baselines    a generic same-box optimizer and a local profile-likelihood projection
sensitivity  declared loading drift, and truths that violate the model
runtime      timing of the shift and response bounds

True responses come from the original mass-conservation equation (`physical`),
solved by bracketed root finding independently of the bounds. Every run appends
one JSON line per record to results/<run_id>/replicates.jsonl and can be
resumed by repeating the command. `bounds/run.py` is the command-line entry.
"""
import json,math,time,resource,itertools,traceback
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq,minimize
from scipy.stats import norm,chi2
from riscpool import identification as I
ROOT=Path(__file__).resolve().parent

def physical(K,xp,M,beta):
    f=brentq(lambda f:(1+beta)*f+np.dot(xp,f/(K+f))-M,0,M/(1+beta),xtol=1e-13,rtol=1e-13)
    return f,f/(K+f)

def fixture(n,seed,aratio=.1,perturb='mixed'):
    rng=np.random.default_rng(seed);x=np.exp(rng.normal(0,.5,n));K=np.exp(rng.uniform(-1.4,1.4,n));f0=1.;beta=.2
    # Set the desired a/sum x by changing all mass units for x (K still physical).
    x*=((1+beta)*f0/aratio)/x.sum()
    factors={'increase':np.full(n,2.),'decrease':np.full(n,.5),
             'mixed':np.where(np.arange(n)%2==0,2.,.5)}[perturb]
    xp=x*factors;q=f0/(K+f0);a=(1+beta)*f0;M=a+x@q
    fp,truth=physical(K,xp,M,beta)
    return {'x':x,'xp':xp,'q':q,'K':K,'f0':f0,'beta':beta,'a':a,'M':M,'truth':truth,'r_true':fp/f0}

def wilson(k,n):
    if not n:return [None,None]
    z=norm.ppf(.975);p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-rad),float(center+rad)]

class Store:
    """Resumable record store of one run: results/<run_id>/replicates.jsonl.

    manifest.json holds the configuration the folder was written with; a run
    resumes into an existing folder only under the same configuration.
    """
    def __init__(self,config,config_path,kind):
        self.c=config;self.start=time.monotonic();self.kind=kind;self.out=ROOT/'results'/config['run_id'];self.out.mkdir(parents=True,exist_ok=True)
        self.meta={'config':config,'kind':kind}
        p=self.out/'manifest.json'
        if p.exists():
            old=json.loads(p.read_text())
            if any(old.get(k)!=v for k,v in self.meta.items()):raise RuntimeError(f"results/{config['run_id']} was written with a different configuration; use another run_id or remove the folder")
        else:p.write_text(json.dumps(self.meta,indent=2))
        self.rows=[];self.done=set();self.file=self.out/'replicates.jsonl'
        if self.file.exists():
            for line in self.file.read_text().splitlines():
                row=json.loads(line);self.rows.append(row);self.done.add(row['id'])
        self.new=0
    def record(self,key,fn):
        if key in self.done:return
        if time.monotonic()-self.start>self.c.get('wall_cap_seconds',7200):raise TimeoutError('wall-time cap of this invocation reached; repeat the command to resume the remaining records')
        t=time.perf_counter();cpu=time.process_time()
        row={'id':key,'status':'OK','seed':self.c['seed'],'name':self.kind}
        try:row['values']=fn()
        except Exception as e:row.update(status='FAILED',values={},traceback=traceback.format_exc(),error=repr(e))
        row.update(elapsed_s=time.perf_counter()-t,cpu_s=time.process_time()-cpu,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        with self.file.open('a') as f:f.write(json.dumps(I.json_safe(row),allow_nan=False)+'\n');f.flush()
        self.rows.append(row);self.done.add(key);self.new+=1
        if self.new%100==0:print(self.kind,self.new,'new records',round(time.monotonic()-self.start,1),'seconds',flush=True)
    def finish(self):
        result={'name':self.kind,'status':'OK' if all(r['status']=='OK' for r in self.rows) else 'FAILED','records':len(self.rows),'failures':sum(r['status']!='OK' for r in self.rows),'new_records_this_invocation':self.new,'wall_seconds_this_invocation':time.monotonic()-self.start,'aggregate_record_wall_s':sum(r['elapsed_s'] for r in self.rows),'aggregate_record_cpu_s':sum(r['cpu_s'] for r in self.rows),'max_rss_kib':max([r['max_rss_kib'] for r in self.rows]or[0])}
        (self.out/'completion.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return result

def evaluate_intervals(name,l,u,truth,thresholds,seconds):
    l,u,truth=map(np.asarray,[l,u,truth]);cover=(l-1e-8<=truth)&(truth<=u+1e-8)
    decisions=[]
    for t in thresholds:
        d=np.where(l-1e-9>=t,1,np.where(u+1e-9<t,-1,0));correct=((d==1)&(truth>=t))|((d==-1)&(truth<t));false=(d!=0)&~correct
        decisions.append({'threshold':t,'correct_determinate':int(correct.sum()),'false_determinate':int(false.sum()),'undetermined':int((d==0).sum()),'any_false':bool(false.any())})
    return {'method':name,'lower':l.tolist(),'upper':u.tolist(),'width_mean':float(np.mean(u-l)),
            'simultaneous_covered':bool(cover.all()),'marginal_coverage_fraction':float(cover.mean()),'elapsed_s':seconds,'decisions':decisions}

def interval_methods(z,sigma,f,c,db=None):
    q,x,xp=f['q'],f['x'],f['xp'];inds=c['targets'];truth=f['truth'][inds];ab=np.asarray(c['a_design_ratio'])*x.sum();db=[0,0] if db is None else db
    ci=I.simultaneous_logit_intervals(z,sigma,c['alpha']);l=np.array(ci['lower']);u=np.array(ci['upper']);rows=[]
    t=time.perf_counter();b=I.shift_bounds_box(l,u,x,xp,ab,db);sec=time.perf_counter()-t
    rows.append(evaluate_intervals('conservative',I.transport(l[inds],b['lower']),I.transport(u[inds],b['upper']),truth,c.get('thresholds',[]),sec))
    t=time.perf_counter();r=I.response_bounds_box(l,u,x,xp,ab,db,inds);sec=time.perf_counter()-t
    rows.append(evaluate_intervals('sharp',[v['lower'] for v in r['targets']],[v['upper'] for v in r['targets']],truth,c.get('thresholds',[]),sec))
    plugins=[]
    for ar in c.get('plugin_ratios',[]):
        t=time.perf_counter();pred=np.array(I.solve_shift(expit(z),x,xp,ar*x.sum())['response'])[inds]
        plugins.append({'a_ratio':ar,'predictions':pred.tolist(),'mse':float(np.mean((pred-truth)**2)),'elapsed_s':time.perf_counter()-t})
    return {'methods':rows,'plugin_fits':plugins,'q_lower':l.tolist(),'q_upper':u.tolist(),
            'simultaneous_source_covered':bool(np.all((l<=q)&(q<=u))),
            'shift_bounds':[b['lower'],b['upper']], 'maximum_scaled_residual':b['max_scaled_residual']}

def simulate(c,path):
    st=Store(c,path,'simulate');scenarios=list(itertools.product(c['n'],c['sigma'],c['a_ratio'],c['perturbations']))
    for s,(n,sigma,ar,perturb) in enumerate(scenarios):
        f=fixture(n,c['seed']+s,ar,perturb)
        fp=st.out/f'fixture_{s:02d}.json'
        if not fp.exists():fp.write_text(json.dumps(I.json_safe(f),indent=2))
        for rep in range(c['replicates']):
            seed=c['seed']+100000+s*1000+rep
            def work():
                z=logit(f['q'])+np.random.default_rng(seed).normal(0,sigma,n)
                return {'scenario':s,'n':n,'sigma':sigma,'a_ratio':ar,'perturbation':perturb,'replicate':rep,'measurement_seed':seed,'z':z.tolist(),'targets':c['targets'],'truth':f['truth'][c['targets']].tolist(),**interval_methods(z,sigma,f,c)}
            st.record(f'{s}:{rep}',work)
    return st.finish()

def exact_scale_predictions(q,x,xp,cal,target):
    ex=I.identified_set_exact(q,x,xp)
    def response(a):
        if a==0:
            d=float((xp-x)@q);r=ex['lower'] if d>0 else ex['upper']
            return float(I.transport(q[target],r))
        if math.isinf(a):return float(q[target])
        return I.solve_shift(q,x,xp,a)['response'][target]
    return sorted([response(cal['lower']),response(cal['upper'])])

def calibration(c,path):
    st=Store(c,path,'calibration');f=fixture(c['n'],c['seed'],c['a_ratio'],'mixed');i=c['target'];q,x=f['q'],f['x']
    before=I.identified_set_exact(q,x,f['xp']);old=[before['response_lower'][i],before['response_upper'][i]]
    for kind,mult in c['calibration_factors'].items():
        _,caltruth=physical(f['K'],x*mult,f['M'],f['beta'])
        for si,sigma in enumerate(c['sigma']):
            for rep in range(c['replicates']):
                seed=c['seed']+1000*si+rep # paired across interventions
                def work():
                    z=float(logit(caltruth[i])+np.random.default_rng(seed).normal(0,sigma));ci=I.simultaneous_logit_intervals([z],sigma,c['alpha']);bounds=[ci['lower'][0],ci['upper'][0]]
                    cal=I.calibrate_interval(q,x,x*mult,i,bounds)
                    out={'kind':kind,'sigma':sigma,'replicate':rep,'measurement_seed':seed,'z_cal':z,'qcal_true':float(caltruth[i]),'qcal_interval':bounds,'calibration_set':cal,'before':old,'heldout_truth':float(f['truth'][i]),'true_a':f['a']}
                    if cal['status']=='empty':out.update(covered=False,width=None,empty=True,unbounded=False)
                    else:
                        pred=exact_scale_predictions(q,x,f['xp'],cal,i)
                        out.update(after=pred,covered=pred[0]-1e-8<=f['truth'][i]<=pred[1]+1e-8,width=pred[1]-pred[0],empty=False,unbounded=math.isinf(cal['upper']),scale_covered=cal['lower']<=f['a']<=cal['upper'])
                    return out
                st.record(f'{kind}:{si}:{rep}',work)
    return st.finish()

def constrained_extrema(z,sigma,x,xp,ab,target,starts,cutoff=None,ql=None,qu=None,maxiter=300,ftol=1e-10):
    """Local SLSQP projection, same nuisance q,a and conservation constraints.

    For likelihood, projecting the LR ball equals the union of responses whose
    constrained prediction profile has LR<=cutoff. It avoids a response grid.
    No claim that a local solve attains the global projection is made.
    """
    n=len(x);S=x.sum();records=[];bounds=[(-math.sqrt(cutoff),math.sqrt(cutoff))]*n if cutoff is not None else list(zip((logit(ql)-z)/sigma,(logit(qu)-z)/sigma))
    bounds += [(math.log(ab[0]/S),math.log(ab[1]/S)),(-40,40)]
    def unpack(t):return expit(z+sigma*t[:n]),S*math.exp(t[n]),math.exp(t[n+1])
    def equality(t):
        q,a,r=unpack(t);return (a*(r-1)+np.dot(xp,I.transport(q,r))-np.dot(x,q))/S
    def eqjac(t):
        q,a,r=unpack(t);d=1+(r-1)*q;u=q*(1-q)/d**2;v=r/d**2
        return np.r_[(xp*v-x)*q*(1-q)*sigma/S,a*(r-1)/S,(a+xp@u)*r/S]
    constraints=[{'type':'eq','fun':equality,'jac':eqjac}]
    if cutoff is not None:constraints.append({'type':'ineq','fun':lambda t:cutoff-t[:n]@t[:n],'jac':lambda t:np.r_[-2*t[:n],0,0]})
    endpoints=[]
    for sign in [1,-1]:
        vals=[]
        for ar in starts:
            a=ar*S;r=I.solve_shift(expit(z),x,xp,a)['r'];t0=np.r_[np.zeros(n),math.log(ar),math.log(r)]
            def obj(t):
                q,a,r=unpack(t);return sign*float(I.transport(q[target],r))
            def jac(t):
                q,a,r=unpack(t);d=1+(r-1)*q[target];j=np.zeros(n+2);j[target]=sign*r/d**2*q[target]*(1-q[target])*sigma;j[-1]=sign*q[target]*(1-q[target])/d**2*r;return j
            fit=minimize(obj,t0,jac=jac,bounds=bounds,constraints=constraints,method='SLSQP',options={'maxiter':maxiter,'ftol':ftol})
            eq=abs(equality(fit.x));ineq=float(cutoff-fit.x[:n]@fit.x[:n]) if cutoff is not None else 0.
            good=bool(fit.success and eq<1e-8 and ineq>=-1e-7)
            row={'side':'lower' if sign==1 else 'upper','start_a_ratio':ar,'success':good,'solver_success':bool(fit.success),'status':int(fit.status),'message':str(fit.message),'iterations':int(fit.nit),'evaluations':int(fit.nfev),'equality_residual':eq,'likelihood_slack':ineq,'response':float(sign*fit.fun),'logr':float(fit.x[-1]),'parameters':fit.x.tolist()};records.append(row)
            if good:vals.append(float(sign*fit.fun))
        endpoints.append((min(vals) if sign==1 else max(vals)) if vals else None)
    return {'lower':endpoints[0],'upper':endpoints[1],'fits':records,'local_only':True,'profile_cutoff':cutoff,'artificial_logr_bound':[-40,40]}

def baselines(c,path):
    st=Store(c,path,'baselines')
    for kind in ['generic','profile']:
        n=c[kind+'_n'];f=fixture(n,c['seed']+n,c['a_ratio'],'mixed');ab=np.asarray(c['a_design_ratio'])*f['x'].sum()
        for rep in range(c[kind+'_replicates']):
            seed=c['seed']+n*1000+rep
            def work():
                z=logit(f['q'])+np.random.default_rng(seed).normal(0,c['sigma'],n);ci=I.simultaneous_logit_intervals(z,c['sigma'],c['alpha']);l=np.array(ci['lower']);u=np.array(ci['upper'])
                exact=I.response_bounds_box(l,u,f['x'],f['xp'],ab,targets=[0])['targets'][0]
                fit=constrained_extrema(z,c['sigma'],f['x'],f['xp'],ab,0,c['starts_a_ratio'],cutoff=chi2.ppf(1-c['alpha'],1) if kind=='profile' else None,ql=l,qu=u,maxiter=c['max_iterations'],ftol=c['ftol'])
                finite=fit['lower'] is not None and fit['upper'] is not None
                return {'kind':kind,'n':n,'replicate':rep,'measurement_seed':seed,'z':z.tolist(),'truth':float(f['truth'][0]),'fit':fit,'sharp_bonferroni':[exact['lower'],exact['upper']],
                        'covered':bool(finite and fit['lower']-1e-8<=f['truth'][0]<=fit['upper']+1e-8),'width':fit['upper']-fit['lower'] if finite else None,
                        'endpoint_error':max(abs(fit['lower']-exact['lower']),abs(fit['upper']-exact['upper'])) if finite and kind=='generic' else None}
            st.record(f'{kind}:{rep}',work)
    return st.finish()

def sensitivity(c,path):
    st=Store(c,path,'sensitivity');f=fixture(c['n'],c['seed'],c['a_ratio'],'mixed');S=f['x'].sum()
    for rep in range(c['replicates']):
        seed=c['seed']+100000+rep
        z=logit(f['q'])+np.random.default_rng(seed).normal(0,c['sigma'],c['n'])
        for j,ratios in enumerate(c['delta_design_ratios']):
            def drift():
                # deterministic midpoint truth lies in each disclosed absolute interval
                delta=np.mean(ratios)*S;_,truth=physical(f['K'],f['xp'],f['M']+delta,f['beta']);ff=dict(f,truth=truth)
                return {'kind':'loading_box','delta_ratios':ratios,'replicate':rep,'measurement_seed':seed,'true_delta':delta,'truth':truth[c['targets']].tolist(),**interval_methods(z,c['sigma'],ff,c,np.array(ratios)*S)}
            st.record(f'drift:{j}:{rep}',drift)
        for mode in c['stress_modes']:
            def stress():
                K=f['K'].copy();beta=f['beta'];M=f['M'];cc=dict(c)
                if mode=='changed_affinity':K*=100
                if mode=='changed_background':beta+=100
                if mode=='drift_outside_interval':M+=5*S
                if mode=='a_truth_excluded':cc['a_design_ratio']=[10,100]
                if mode=='omitted_competitor':
                    # True additional reservoir exists at baseline and is increased 100-fold.
                    ke=.5;xe=S;M+=xe*f['f0']/(ke+f['f0']);_,alltruth=physical(np.r_[K,ke],np.r_[f['xp'],100*xe],M,beta);truth=alltruth[:-1]
                else:_,truth=physical(K,f['xp'],M,beta)
                return {'kind':'stress','mode':mode,'replicate':rep,'measurement_seed':seed,'truth':truth[c['targets']].tolist(),**interval_methods(z,c['sigma'],dict(f,truth=truth),cc)}
            st.record(f'stress:{mode}:{rep}',stress)
    return st.finish()

def runtime(c,path):
    st=Store(c,path,'runtime')
    for n in c['n']:
        f=fixture(n,c['seed']+n);l=expit(logit(f['q'])-.5);u=expit(logit(f['q'])+.5);ab=[1e-4*f['x'].sum(),100*f['x'].sum()]
        for rep in range(c['repeats']):
            def work():
                t=time.perf_counter();I.shift_bounds_box(l,u,f['x'],f['xp'],ab);shift=time.perf_counter()-t
                t=time.perf_counter();I.response_bounds_box(l,u,f['x'],f['xp'],ab,targets=c['targets']);target=time.perf_counter()-t
                return {'n':n,'replicate':rep,'shift_seconds':shift,'five_target_seconds':target}
            st.record(f'{n}:{rep}',work)
    return st.finish()

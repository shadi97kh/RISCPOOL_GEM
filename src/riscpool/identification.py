"""Sharp fractional intervention responses for the one-pool conservation model.

All coordinates are interior fractions. Mass inputs must share units. Sharpness
is relative to an independent rectangular region, not an arbitrary joint region.
Float64 endpoints carry diagnostics but are not outward interval certificates.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq
from scipy.stats import norm

RTOL = 2e-11
RESIDUAL_TOL = 1e-10
ASSUMPTIONS = ['known consistently scaled abundances', 'calibrated interior fractions',
               'invariant positive affinities', 'fixed linear background',
               'complete changing competitors', 'one effective binding state']

class InvalidInput(ValueError):
    pass
class InfeasibleRegion(ValueError):
    pass
class NumericalFailure(RuntimeError):
    pass

def _vector(v, name):
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or not len(v) or not np.all(np.isfinite(v)):
        raise InvalidInput(f'{name}: nonempty finite one-dimensional vector required')
    return v

def _profile(q, x, xp):
    q, x, xp = (_vector(v, n) for v, n in [(q,'q'), (x,'x'), (xp,'xp')])
    if q.shape != x.shape or q.shape != xp.shape:
        raise InvalidInput('q, x and xp must have equal shape')
    if np.any((q <= 0) | (q >= 1)) or np.any(x < 0) or np.any(xp < 0):
        raise InvalidInput('require interior fractions and nonnegative abundances')
    return q, x, xp

def _pair(v, name, positive=False):
    v = _vector(v, name)
    if len(v) != 2 or v[0] > v[1] or (positive and v[0] <= 0):
        raise InvalidInput(f'{name}: ordered finite endpoints required')
    return v

def _box(l, u, x, xp, ab, db):
    l, x, xp = _profile(l, x, xp)
    u, _, _ = _profile(u, x, xp)
    if np.any(l > u):
        raise InvalidInput('q lower exceeds upper')
    ab, db = _pair(ab, 'a bounds', True), _pair(db, 'delta bounds')
    if ab[0] + np.dot(x, l) + db[0] <= 0:
        raise InfeasibleRegion('whole-box positive post-pool condition fails')
    return l, u, x, xp, ab, db

def transport(q, r):
    q = np.asarray(q, dtype=float)
    if np.any(~np.isfinite(q)) or np.any((q <= 0) | (q >= 1)):
        raise InvalidInput('transport requires interior finite q')
    if not np.isscalar(r) or np.isnan(r) or r < 0:
        raise InvalidInput('r must be a nonnegative scalar')
    if r == 0:
        return np.zeros_like(q)
    if np.isposinf(r):
        return np.ones_like(q)  # limiting endpoint, never a finite witness
    return expit(logit(q) + math.log(r))

def _g(q, r, x, xp):
    if abs(r - 1) < 0.5:
        return (xp - x)*q + xp*(r-1)*q*(1-q)/(1+(r-1)*q)
    return xp*transport(q,r) - x*q

def _root(fun, mass_scale, *, max_bracket=1024, maxiter=250):
    """Bracketed Brent solve, followed by an explicitly verified small bracket."""
    if not np.isfinite(mass_scale) or mass_scale <= 0:
        raise NumericalFailure('invalid arithmetic scale')
    evaluations = 0
    def f(r):
        nonlocal evaluations
        evaluations += 1
        val = float(fun(r))/mass_scale
        if not np.isfinite(val):
            raise NumericalFailure('nonfinite residual during root solve')
        return val
    lo, hi = 0., 1.
    flo, fhi = f(lo), f(hi)
    if flo >= 0:
        raise InfeasibleRegion('no strictly positive root in supplied region')
    nb = 0
    while fhi < 0 and nb < max_bracket:
        hi *= 2
        if not np.isfinite(hi):
            raise NumericalFailure('upper bracket overflow')
        fhi = f(hi); nb += 1
    if fhi < 0:
        raise NumericalFailure('bracketing budget exhausted')
    try:
        r, info = brentq(f, lo, hi, xtol=np.nextafter(0.,1.), rtol=RTOL/8,
                         maxiter=maxiter, full_output=True)
    except (RuntimeError, ValueError) as e:
        raise NumericalFailure(str(e)) from e
    if r <= 0 or not np.isfinite(r):
        raise NumericalFailure('positive finite root lost to rounding')
    # Verify both a tight sign bracket and a scale-aware equation residual.
    radius = max(RTOL*abs(r)/2, np.spacing(r)*8)
    left, right = max(0., r-radius), r+radius
    fl, fr = f(left), f(right)
    if fl > 0 or fr < 0:
        raise NumericalFailure('refined root lacks required sign bracket')
    residual = abs(f(r))
    if residual > RESIDUAL_TOL:
        raise NumericalFailure(f'scaled residual {residual} exceeds tolerance')
    return {'r':float(r), 'bracket':[float(left),float(right)],
            'bracket_width':float(right-left), 'iterations':int(info.iterations) if fhi != 0 else 0,
            'bracketing_doublings':nb, 'evaluations':evaluations,
            'scaled_residual':residual, 'mass_scale':float(mass_scale),
            'rtol':RTOL, 'residual_tolerance':RESIDUAL_TOL,
            'formal_outward_certificate':False}

def solve_shift(q, x, xp, a, delta=0.):
    q,x,xp = _profile(q,x,xp)
    if not np.isfinite(a) or a <= 0 or not np.isfinite(delta):
        raise InvalidInput('a must be finite positive; delta finite')
    b0 = float(x@q)
    if a+b0+delta <= 0:
        raise InfeasibleRegion('nonpositive post-intervention pool')
    scale = max(float(x.sum()),float(xp.sum()),float(a),abs(float(delta)))
    out = _root(lambda r: a*(r-1)+_g(q,r,x,xp).sum()-delta, scale)
    out.update(response=transport(q,out['r']).tolist(), assumptions=ASSUMPTIONS)
    return out

def identified_set_exact(q, x, xp, a_bounds=None):
    q,x,xp = _profile(q,x,xp); b0=float(x@q)
    if b0 <= 0:
        raise InvalidInput('unrestricted exact-profile theorem requires B0>0')
    if a_bounds is not None:
        ab=_pair(a_bounds,'a bounds',True)
        rs=[solve_shift(q,x,xp,a) for a in ab]
        order=np.argsort([v['r'] for v in rs]); low,high=[rs[i]['r'] for i in order]
        attained=[True,True]; diagnostics=rs
    else:
        d=float((xp-x)@q)
        if d == 0:
            low=high=1.;attained=[True,True];diagnostics=[]
        elif b0 >= xp.sum():
            low,high=1.,math.inf;attained=[False,False];diagnostics=[]
        else:
            scale=max(float(x.sum()),float(xp.sum()))
            root=_root(lambda r: float(xp@transport(q,r))-b0,scale)
            low,high=sorted([1.,root['r']]);attained=[False,False];diagnostics=[root]
    return {'lower':low,'upper':high,'attained':attained,'bounded':math.isfinite(high),
            'response_lower':transport(q,low).tolist(),'response_upper':transport(q,high).tolist(),
            'sharpness':'joint one-dimensional transport curve; marginal products not jointly sharp',
            'diagnostics':diagnostics,'assumptions':ASSUMPTIONS+['fixed pool within intervention']}

def _extrema(r,l,u,x,xp):
    gl,gu=_g(l,r,x,xp),_g(u,r,x,xp)
    qmin=np.where(gl<=gu,l,u).copy();qmax=np.where(gl>=gu,l,u).copy()
    if r > 0 and r != 1:
        good=(x>0)&(xp>0)&(l<u)
        # The derivative ratio is evaluated logarithmically, preserving signs
        # when xp*r would overflow. A stationary root is bracketed by q limits.
        dl=np.log(xp[good])+math.log(r)-2*np.log1p((r-1)*l[good])-np.log(x[good])
        du=np.log(xp[good])+math.log(r)-2*np.log1p((r-1)*u[good])-np.log(x[good])
        inds=np.flatnonzero(good)[(dl*du < 0)]
        if len(inds):
            if abs(r-1)>1e-6:
                roots=(np.exp((np.log(xp[inds])+math.log(r)-np.log(x[inds]))/2)-1)/(r-1)
            else:
                roots=np.array([brentq(lambda q:np.log(xp[j])+math.log(r)-2*np.log1p((r-1)*q)-np.log(x[j]),l[j],u[j],xtol=1e-15) for j in inds])
            roots=np.minimum(u[inds],np.maximum(l[inds],roots))  # rounding of stationary point only
            if r>1:qmax[inds]=roots
            else:qmin[inds]=roots
    return qmin,qmax

def _envelopes(r,l,u,x,xp,ab,db):
    qmin,qmax=_extrema(r,l,u,x,xp)
    amin,amax=(ab[0],ab[1]) if r>=1 else (ab[1],ab[0])
    hmin=float(amin*(r-1)+_g(qmin,r,x,xp).sum()-db[1])
    hmax=float(amax*(r-1)+_g(qmax,r,x,xp).sum()-db[0])
    return hmin,hmax,qmin,qmax,float(amin),float(amax)

def residual_envelopes(r,q_lower,q_upper,x,xp,a_bounds,delta_bounds=(0.,0.)):
    if not np.isfinite(r) or r<0:raise InvalidInput('finite nonnegative envelope r required')
    l,u,x,xp,ab,db=_box(q_lower,q_upper,x,xp,a_bounds,delta_bounds)
    mn,mx,ql,qu,al,au=_envelopes(r,l,u,x,xp,ab,db)
    return {'minimum':mn,'maximum':mx,
            'minimum_witness':{'q':ql.tolist(),'a':al,'delta':float(db[1])},
            'maximum_witness':{'q':qu.tolist(),'a':au,'delta':float(db[0])}}

def _bound(l,u,x,xp,ab,db,lower):
    component=1 if lower else 0
    scale=max(float(x.sum()),float(xp.sum()),float(ab[1]),float(np.max(abs(db))))
    root=_root(lambda r:_envelopes(r,l,u,x,xp,ab,db)[component],scale)
    _,_,ql,qu,al,au=_envelopes(root['r'],l,u,x,xp,ab,db)
    q,a,d=(qu,au,db[0]) if lower else (ql,al,db[1])
    return root, {'q':q.tolist(),'a':a,'delta':float(d)}

def shift_bounds_box(q_lower,q_upper,x,xp,a_bounds,delta_bounds=(0.,0.)):
    l,u,x,xp,ab,db=_box(q_lower,q_upper,x,xp,a_bounds,delta_bounds)
    low,wl=_bound(l,u,x,xp,ab,db,True);high,wu=_bound(l,u,x,xp,ab,db,False)
    return {'lower':low['r'],'upper':high['r'],'attained':[True,True],'bounded':True,
            'sharpness':'sharp common-shift interval for stated independent box',
            'lower_witness':wl,'upper_witness':wu,'diagnostics':[low,high],
            'max_scaled_residual':max(low['scaled_residual'],high['scaled_residual']),
            'assumptions':ASSUMPTIONS+['independent rectangular uncertainty','whole-box positive pool']}

def response_bounds_box(q_lower,q_upper,x,xp,a_bounds,delta_bounds=(0.,0.),targets=None):
    l,u,x,xp,ab,db=_box(q_lower,q_upper,x,xp,a_bounds,delta_bounds)
    if targets is None: targets=list(range(len(l)))
    if any(not isinstance(i,(int,np.integer)) or i<0 or i>=len(l) for i in targets):
        raise InvalidInput('invalid target index')
    results=[]
    for i in targets:
        ul=u.copy();ul[i]=l[i]
        lr,wl=_bound(l,ul,x,xp,ab,db,True)
        lu=l.copy();lu[i]=u[i]
        ur,wu=_bound(lu,u,x,xp,ab,db,False)
        low=float(transport(l[i],lr['r']));high=float(transport(u[i],ur['r']))
        results.append({'target_index':int(i),'lower':low,'upper':high,'attained':[True,True],
                        'bounded':True,'lower_witness':wl,'upper_witness':wu,
                        'diagnostics':[lr,ur],
                        'conservative_change':[low-float(u[i]),high-float(l[i])],
                        'absolute_response':[float(xp[i])*low,float(xp[i])*high]})
    return {'targets':results,'sharpness':'sharp marginal RESPONSE over independent box; endpoints across targets need not coexist',
            'change_sharp':False,'assumptions':ASSUMPTIONS+['independent rectangular uncertainty'],
            'formal_outward_certificate':False}

def reconstruct_witness(q,x,xp,a,delta=0.,beta=0.):
    q,x,xp=_profile(q,x,xp)
    if not np.isfinite(beta) or beta<0:raise InvalidInput('beta must be finite nonnegative')
    root=solve_shift(q,x,xp,a,delta);f0=a/(1+beta);K=f0*(1-q)/q;M=a+float(x@q)
    fp=f0*root['r'];out=fp/(K+fp)
    residuals=[(1+beta)*f0+float(x@(f0/(K+f0)))-M,
               (1+beta)*fp+float(xp@out)-(M+delta)]
    return {'q':q.tolist(),'a':float(a),'delta':float(delta),'beta':float(beta),
            'f0':float(f0),'K':K.tolist(),'M':M,'post_pool':M+delta,
            'fprime':float(fp),'response':out.tolist(), 'absolute_response':(xp*out).tolist(),
            'physical_residuals':residuals,'root':root}

def _cal_inputs(q,x,xcal,i,c):
    q,x,xcal=_profile(q,x,xcal)
    if not isinstance(i,(int,np.integer)) or i<0 or i>=len(q):raise InvalidInput('invalid calibration target')
    if np.any(~np.isfinite(c)) or np.any(np.asarray(c)<=0) or np.any(np.asarray(c)>=1):
        raise InvalidInput('calibration fractions must be interior')
    if x@q<=0:raise InvalidInput('calibration requires B0>0')
    return q,x,xcal

def calibrate_exact(q,x,xcal,target_index,qcal):
    q,x,xcal=_cal_inputs(q,x,xcal,target_index,qcal)
    r=float(np.exp(logit(qcal)-logit(q[target_index])))
    if not np.isfinite(r) or r==0:raise NumericalFailure('calibration odds ratio overflow/underflow')
    if r==1:
        if float((xcal-x)@q)==0:return {'status':'uninformative','lower':0.,'upper':math.inf,'attained':[False,False]}
        return {'status':'empty','reason':'unchanged target but unbalanced demand'}
    a=-float(_g(q,r,x,xcal).sum())/(r-1)
    if not np.isfinite(a):raise NumericalFailure('nonfinite calibration scale')
    if a<=0:return {'status':'empty','reason':'nonpositive inferred scale','inferred_a':a}
    d=1+(r-1)*q;bp=float(xcal@(q*(1-q)/d**2))
    return {'status':'identified','a':a,'r':r,'da_dr':-(a+bp)/(r-1),
            'weak_diagnostic_abs_r_minus_one':abs(r-1),'lower':a,'upper':a,'attained':[True,True]}

def calibrate_interval(q,x,xcal,target_index,qcal_interval):
    ci=_pair(qcal_interval,'calibration interval')
    q,x,xcal=_cal_inputs(q,x,xcal,target_index,ci)
    ex=identified_set_exact(q,x,xcal)
    if ex['lower']==ex['upper']==1:
        return {'status':'uninformative','lower':0.,'upper':math.inf,'attained':[False,False]} if ci[0]<=q[target_index]<=ci[1] else {'status':'empty','reason':'balanced intervention inconsistent with interval'}
    obs=np.exp(logit(ci)-logit(q[target_index]))
    left=max(float(obs[0]),ex['lower']);right=min(float(obs[1]),ex['upper'])
    al=left>ex['lower'];ar=right<ex['upper']
    if left>right or (left==right and not(al and ar)):
        return {'status':'empty','reason':'measurement interval misses feasible open shift set'}
    def inv(r):
        if r==1:return math.inf
        if r in [ex['lower'],ex['upper']]:return 0.
        return -float(_g(q,r,x,xcal).sum())/(r-1)
    vals=[inv(left),inv(right)];flags=[al,ar]
    order=np.argsort(vals)
    return {'status':'interval','lower':vals[order[0]],'upper':vals[order[1]],
            'attained':[flags[order[0]],flags[order[1]]],
            'shift_interval':[left,right],'bounded':all(np.isfinite(vals)),
            'scope':'exact baseline; interval calibrated target; fixed loading'}

def simultaneous_logit_intervals(z,sigma,alpha=.05):
    z=_vector(z,'z');sig=np.broadcast_to(np.asarray(sigma,dtype=float),z.shape)
    if np.any(~np.isfinite(sig)) or np.any(sig<=0) or not 0<alpha<1:
        raise InvalidInput('positive known sigma and alpha in (0,1) required')
    crit=norm.isf(alpha/(2*len(z)))
    l,u=expit(z-crit*sig),expit(z+crit*sig)
    if np.any(l<=0) or np.any(u>=1):raise NumericalFailure('confidence endpoint saturation; no clipping extension implemented')
    return {'lower':l.tolist(),'upper':u.tolist(),'alpha':alpha,'critical_value':float(crit),
            'observation_model':'known-variance Gaussian logit assay','coverage':'simultaneous at least 1-alpha under stated model'}

def certify_response_threshold(response_bounds,threshold,numerical_guard=1e-9):
    if not np.isfinite(threshold) or not 0<=threshold<=1 or numerical_guard<0:
        raise InvalidInput('invalid response threshold/guard')
    rows=response_bounds.get('targets',[response_bounds]);out=[]
    for row in rows:
        l,u=row['lower'],row['upper']
        label='above' if l-numerical_guard>=threshold else 'below' if u+numerical_guard<threshold else 'undetermined'
        out.append({'target_index':row.get('target_index'),'decision':label,'threshold':threshold,
                    'numerical_guard':numerical_guard,'formal_certificate':False})
    return out

def json_safe(value):
    if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [json_safe(v) for v in value]
    if isinstance(value,(np.bool_,)):return bool(value)
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(float,np.floating)):
        if math.isnan(value):return 'NaN_numerical_failure'
        if math.isinf(value):return 'infinity' if value>0 else '-infinity'
        return float(value)
    return value

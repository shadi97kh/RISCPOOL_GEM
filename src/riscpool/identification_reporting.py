"""The reporting rule and calibration with a noisy source.

The functions of `identification` raise on an infeasible region or a numerical
failure. The report_* functions here return a report for every valid input:
an interval per target, the full range [0, 1] with a reason when the region is
infeasible or the computation fails (`fallback`), or an empty set when a
calibration measurement is incompatible with the source region (`empty`).
Invalid inputs still raise InvalidInput. Mathematical guarantees are in real
arithmetic; the checked float64 brackets are not outward-rounding certificates.
All mass inputs must use a common explicitly declared unit.
"""
import math
import numpy as np
from . import identification as I

OUTPUT_GUARD = 1e-10
SCALE_LOG_TOL = 1e-6

def _contract(x,xp,ab,db,targets,mass_units):
    if mass_units != 'common_mass':
        raise I.InvalidInput('mass_units must attest common_mass; fractions are not masses')
    x,xp=I._vector(x,'x'),I._vector(xp,'xp')
    if x.shape!=xp.shape or np.any(x<0) or np.any(xp<0):
        raise I.InvalidInput('equal-shaped nonnegative abundance vectors required')
    ab,db=I._pair(ab,'scale bounds',True),I._pair(db,'drift bounds')
    ids=list(range(len(x))) if targets is None else list(targets)
    if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,(int,np.integer)) or i<0 or i>=len(x) for i in ids):
        raise I.InvalidInput('nonempty distinct valid target indices required')
    return x,xp,ab,db,ids

def _obs(z,sigma,n,alpha):
    z=I._vector(z,'logit observations')
    try:sig=np.broadcast_to(np.asarray(sigma,dtype=float),z.shape)
    except ValueError as e:raise I.InvalidInput('noise dimensions do not match') from e
    if len(z)!=n or np.any(~np.isfinite(sig)) or np.any(sig<=0) or not np.isscalar(alpha) or not 0<alpha<1:
        raise I.InvalidInput('finite observations, positive known SDs, matching dimensions and 0<alpha<1 required')
    return z,sig

def fallback(ids,reason):
    return {'status':'fallback','reason':str(reason),'targets':[{'target_index':int(i),'lower':0.,'upper':1.} for i in ids],
            'sharp':False,'formal_outward_certificate':False,'decision_policy':'abstain'}

def empty(ids,reason):
    return {'status':'empty','reason':str(reason),'targets':[{'target_index':int(i),'lower':None,'upper':None} for i in ids],
            'sharp':False,'formal_outward_certificate':False,'decision_policy':'abstain','coverage_convention':'failure; empty-set width zero, also report nonempty widths'}

def _checked_box(l,u,x,xp,ab,db,ids,method):
    if method=='sharp':
        raw=I.response_bounds_box(l,u,x,xp,ab,db,ids)
        rows=[]
        for j in raw['targets']:
            i=j['target_index'];d=j['diagnostics']
            lo=float(I.transport(l[i],d[0]['bracket'][0]));hi=float(I.transport(u[i],d[1]['bracket'][1]))
            if not np.isfinite(lo+hi) or lo>hi:raise I.NumericalFailure('unordered transported brackets')
            rows.append({'target_index':i,'lower':max(0.,lo-OUTPUT_GUARD),'upper':min(1.,hi+OUTPUT_GUARD)})
    else:
        raw=I.shift_bounds_box(l,u,x,xp,ab,db);d=raw['diagnostics']
        rows=[{'target_index':int(i),'lower':max(0.,float(I.transport(l[i],d[0]['bracket'][0]))-OUTPUT_GUARD),
               'upper':min(1.,float(I.transport(u[i],d[1]['bracket'][1]))+OUTPUT_GUARD)} for i in ids]
    return {'status':'interval','targets':rows,'sharp':False,'mathematical_projection':'sharp rectangle' if method=='sharp' else 'conservative common-shift propagation',
            'numerical_scope':'checked sign brackets plus output guard; no formal outward certificate','formal_outward_certificate':False,'diagnostics':raw}

def report_box(l,u,x,xp,a_bounds,delta_bounds=(0.,0.),targets=None,*,method='sharp',mass_units='common_mass'):
    x,xp,ab,db,ids=_contract(x,xp,a_bounds,delta_bounds,targets,mass_units)
    l,_,_=I._profile(l,x,xp);u,_,_=I._profile(u,x,xp)
    if np.any(l>u) or method not in ('sharp','conservative'):raise I.InvalidInput('invalid box/method')
    try:return _checked_box(l,u,x,xp,ab,db,ids,method)
    except (I.InfeasibleRegion,I.NumericalFailure) as e:return fallback(ids,e)

def report_response(z,sigma,x,xp,a_bounds,delta_bounds=(0.,0.),targets=None,*,alpha=.05,method='sharp',mass_units='common_mass'):
    x,xp,ab,db,ids=_contract(x,xp,a_bounds,delta_bounds,targets,mass_units)
    z,sig=_obs(z,sigma,len(x),alpha)
    if method not in ('sharp','conservative'):raise I.InvalidInput('unknown interval method')
    try:
        ci=I.simultaneous_logit_intervals(z,sig,alpha)
        result=_checked_box(np.asarray(ci['lower']),np.asarray(ci['upper']),x,xp,ab,db,ids,method)
        result['source_region']=ci
        return result
    except (I.InfeasibleRegion,I.NumericalFailure) as e:return fallback(ids,e)

def calibration_scale_box(l,u,x,xcal,a_bounds,target,c_interval,*,log_tolerance=SCALE_LOG_TOL):
    """Conservative numerical enclosure of the exact compatible scale projection.

    Requires componentwise additions and zero calibration loading drift. The
    subsequent q-box times this scale interval discards dependence, hence is an
    outer relaxation. Finite external bounds are restrictions, not infinity caps.
    """
    x,xcal,ab,db,ids=_contract(x,xcal,a_bounds,[0,0],[target],'common_mass')
    l,_,_=I._profile(l,x,xcal);u,_,_=I._profile(u,x,xcal)
    ci=I._pair(c_interval,'calibration fraction interval')
    if np.any(l>u) or np.any(xcal<x) or ci[0]<=0 or ci[1]>=1 or not 0<log_tolerance<=.01:
        raise I.InvalidInput('ordered interior intervals and componentwise calibration additions required')
    calls=0
    def env(a):
        nonlocal calls
        calls+=1
        r=_checked_box(l,u,x,xcal,[a,a],[0,0],[target],'sharp')['targets'][0]
        return r['lower'],r['upper']
    if np.array_equal(x,xcal):
        if ci[1]<l[target] or ci[0]>u[target]:return {'status':'empty','reason':'no-op calibration interval incompatible with source box','envelope_calls':0}
        return {'status':'interval','lower':float(ab[0]),'upper':float(ab[1]),'external_boundary':[True,True],'envelope_calls':0,'no_op':True,'intrinsically_unbounded':False}
    eL,eU=env(ab[0]),env(ab[1])
    if eU[1]<ci[0] or eL[0]>ci[1]:return {'status':'empty','reason':'calibration region has no compatible external scale','envelope_calls':calls}
    left,right=map(math.log,ab)
    lower,upper=float(ab[0]),float(ab[1]);iterations=[0,0]
    # Relaxed envelopes (lower enlarged downward, upper upward) ensure outward
    # inversion. Keep the OUTER bisection endpoints, never root centers.
    if eL[1]<ci[0]:
        lo,hi=left,right
        while hi-lo>log_tolerance:
            mid=(lo+hi)/2
            if env(math.exp(mid))[1]>=ci[0]:hi=mid
            else:lo=mid
            iterations[0]+=1
        lower=math.exp(lo)
    if eU[0]>ci[1]:
        lo,hi=left,right
        while hi-lo>log_tolerance:
            mid=(lo+hi)/2
            if env(math.exp(mid))[0]<=ci[1]:lo=mid
            else:hi=mid
            iterations[1]+=1
        upper=math.exp(hi)
    if lower>upper:return {'status':'empty','reason':'disjoint monotone scale constraints','envelope_calls':calls}
    return {'status':'interval','lower':lower,'upper':upper,'external_boundary':[lower==ab[0],upper==ab[1]],'envelope_calls':calls,
            'iterations':iterations,'log_tolerance':log_tolerance,'intrinsically_unbounded':False,'formal_outward_certificate':False}

def report_calibrated(z,sigma,zcal,sigma_cal,x,xcal,xp,a_bounds,cal_target,targets=None,*,alpha_source=.025,alpha_calibration=.025,delta_bounds=(0.,0.),mass_units='common_mass'):
    x,xp,ab,db,ids=_contract(x,xp,a_bounds,delta_bounds,targets,mass_units)
    z,sig=_obs(z,sigma,len(x),alpha_source)
    zc,sc=_obs([zcal],sigma_cal,1,alpha_calibration)
    xc=I._vector(xcal,'calibration abundance')
    if xc.shape!=x.shape or np.any(xc<x) or not isinstance(cal_target,(int,np.integer)) or not 0<=cal_target<len(x) or alpha_source+alpha_calibration>=1:
        raise I.InvalidInput('invalid calibration design, target or error budget')
    try:
        ci=I.simultaneous_logit_intervals(z,sig,alpha_source);cc=I.simultaneous_logit_intervals(zc,sc,alpha_calibration)
        l,u=np.asarray(ci['lower']),np.asarray(ci['upper'])
        cal=calibration_scale_box(l,u,x,xc,ab,cal_target,[cc['lower'][0],cc['upper'][0]])
        if cal['status']=='empty':res=empty(ids,cal['reason'])
        else:
            res=_checked_box(l,u,x,xp,[cal['lower'],cal['upper']],db,ids,'sharp')
            res['mathematical_projection']='conservative outer relaxation of correlated calibration region'
        res.update(calibration=cal,source_region=ci,calibration_region=cc,alpha_total=alpha_source+alpha_calibration)
        return res
    except (I.InfeasibleRegion,I.NumericalFailure) as e:return fallback(ids,e)

def threshold_decisions(result,thresholds=(.25,.5,.75)):
    if any(not np.isfinite(t) or not 0<t<1 for t in thresholds):raise I.InvalidInput('nontrivial finite fractional thresholds required')
    return [{'target_index':row['target_index'],'threshold':t,'decision':'undetermined' if result['status']!='interval' else
             ('above' if row['lower']-1e-9>=t else 'below' if row['upper']+1e-9<t else 'undetermined')}
            for row in result['targets'] for t in thresholds]

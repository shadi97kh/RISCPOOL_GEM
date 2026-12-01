"""Bounds on the derivatives of the responses over a box, evaluated in float64.

`derivative_bounds` returns constants C[j,k] with |d y_j / d q_k| <= C[j,k] for
every point of a source box times scale interval (in real arithmetic), and from
them epsilon_j = sum_k C[j,k] (u_k - l_k), a bound on how much response j can
vary over the box at a fixed scale. `calibration_sensitivity_lower` returns a
lower bound on the derivative of the calibration response with respect to the
scale.

These numbers are diagnostics. The formulas are evaluated in ordinary floating
point, and the error of the numerically computed compatible scale interval is
not accounted for, so a small epsilon is not used as a stopping rule and does
not certify a refined interval.
"""
from __future__ import annotations
import math
import numpy as np


def _inputs(l, u, x, xp, a_bounds, targets):
    l, u, x, xp = [np.asarray(v, dtype=float) for v in (l,u,x,xp)]
    if l.ndim != 1 or not len(l) or any(v.shape != l.shape for v in (u,x,xp)):
        raise ValueError('equal nonempty vector shapes required')
    if not all(np.all(np.isfinite(v)) for v in (l,u,x,xp)):
        raise ValueError('finite coordinates required')
    ab = np.asarray(a_bounds,dtype=float)
    if ab.shape != (2,) or not np.all(np.isfinite(ab)) or not 0 < ab[0] <= ab[1]:
        raise ValueError('compact positive scale interval required')
    if np.any(l<=0) or np.any(u>=1) or np.any(l>u) or np.any(x<0) or np.any(xp<0):
        raise ValueError('interior source box and nonnegative abundances required')
    ts = list(range(len(l))) if targets is None else list(targets)
    if not ts or len(set(ts))!=len(ts) or any(not isinstance(j,(int,np.integer)) or not 0<=j<len(l) for j in ts):
        raise ValueError('distinct valid target indices required')
    return l,u,x,xp,ab,ts


def derivative_bounds(l,u,x,xp,a_bounds,targets=None):
    """Computable formula for C[j,k] >= |dy_target[j]/dq_k| in real arithmetic.

    Widths are measured in the fraction coordinates q. Both the constants and
    epsilon are float64 diagnostics. Unchanged abundances (x equal to xp) are
    handled exactly. Output rows follow `targets`.
    """
    l,u,x,xp,ab,ts = _inputs(l,u,x,xp,a_bounds,targets)
    amin,amax = map(float,ab)
    n=len(l)
    if np.array_equal(x,xp):
        C=np.eye(n)[ts]
        return dict(targets=ts,root_range=[1.,1.],D_lower=amin,
                    C=C.tolist(),epsilon_by_target=(C@(u-l)).tolist(),
                    scale_Lipschitz=[0.]*len(ts),projection_error_accounted=False,
                    exact_formula_case='future no-op',formal_outward_certificate=False,
                    stopping_rule_permitted=False,coordinate_system='fraction')
    Xl=float(x@l);Xu=float(x@u);S=float(xp@(u/(1.-u)))
    rl=min((amin+Xl)/(amin+S),(amax+Xl)/(amax+S))
    ru=1.+Xu/amin
    change=xp-x
    g1l=float(np.where(change>=0,change*l,change*u).sum())
    g1u=float(np.where(change>=0,change*u,change*l).sum())
    if g1l>=0:ru=min(ru,1.)
    if g1u<=0:rl=max(rl,1.)
    if not (math.isfinite(rl) and math.isfinite(ru) and 0<rl<=ru):
        raise FloatingPointError('analytic root-range evaluation failed')
    def v(q,r): return r/(1.-q+r*q)**2
    def w(q,r): return q*(1.-q)/(1.-q+r*q)**2
    vmin=np.minimum.reduce([v(l,rl),v(l,ru),v(u,rl),v(u,ru)])
    vl=np.clip((1.-l)/l,rl,ru);vu=np.clip((1.-u)/u,rl,ru)
    vmax=np.maximum(v(l,vl),v(u,vu))
    wm_q=np.clip(1./(1.+rl),l,u)
    wmax=w(wm_q,rl)
    wmin=np.minimum(w(l,ru),w(u,ru))
    dmin=float(amin+xp@wmin)
    # Ratio monotonicity avoids replacing both numerator and denominator by
    # unrelated extrema of the same own-target w_j term.
    ratio=np.array([wmax[j]/(amin+float(np.dot(np.delete(xp,j),np.delete(wmin,j)))+xp[j]*wmax[j]) for j in range(n)])
    C=np.empty((len(ts),n))
    off=np.maximum(np.abs(x-xp*vmin),np.abs(x-xp*vmax))
    for row,j in enumerate(ts):
        C[row,:]=ratio[j]*off
        diag=float(vmax[j]+max(0.,x[j]-xp[j]*vmin[j])*ratio[j])
        if xp[j]>0:diag=min(diag,max(float(vmax[j]),float(x[j]/xp[j])))
        C[row,j]=diag
    escale=ratio[ts]*max(abs(rl-1.),abs(ru-1.))
    vals=np.concatenate([C.ravel(),escale,vmin,vmax,wmin,wmax,[dmin]])
    if not np.all(np.isfinite(vals)) or np.any(vals<0):
        raise FloatingPointError('derivative bound overflow/invalid arithmetic')
    return dict(targets=ts,root_range=[float(rl),float(ru)],D_lower=dmin,
                v_lower=vmin.tolist(),v_upper=vmax.tolist(),
                w_lower=wmin.tolist(),w_upper=wmax.tolist(),
                response_over_D_upper=ratio.tolist(),C=C.tolist(),
                epsilon_by_target=(C@(u-l)).tolist(),scale_Lipschitz=escale.tolist(),
                projection_error_accounted=False,formal_outward_certificate=False,
                stopping_rule_permitted=False,coordinate_system='fraction')


def calibration_sensitivity_lower(l,u,x,xcal,a_bounds,target):
    """Real-arithmetic lower bound kappa on d calibration_response / da.

    Returns zero when the calibration abundances equal the source abundances.
    This is a diagnostic formula; it says nothing about the floating-point
    error of the computed scale interval.
    """
    l,u,x,xc,ab,ts=_inputs(l,u,x,xcal,a_bounds,[target])
    if np.any(xc<x):raise ValueError('componentwise calibration additions required')
    if np.array_equal(x,xc):
        return dict(kappa=0.,reason='no-op: intersect source coordinate exactly',
                    formal_outward_certificate=False)
    b=derivative_bounds(l,u,x,xc,ab,[target])
    dmax=float(ab[1]+xc@np.asarray(b['w_upper']))
    hmin=float((xc-x)@l)
    kappa=float(b['w_lower'][target]*hmin/(dmax*dmax))
    if not math.isfinite(kappa) or kappa<=0:
        raise FloatingPointError('strict sensitivity lower bound underflow/invalid arithmetic')
    return dict(kappa=kappa,D_upper=dmax,unit_shift_distance_lower=hmin/dmax,
                formal_outward_certificate=False)

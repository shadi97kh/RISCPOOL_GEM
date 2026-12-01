"""Refinement of the calibrated rectangle by sub-boxes.

The calibrated rectangle is the source box times the interval of resource
scales compatible with the calibration readout. This module splits the source
box into sub-boxes, recomputes the compatible scale interval in each sub-box,
bounds the future responses on each sub-box, and reports the union over
sub-boxes, which is contained in the rectangle bounds.

Feasible points ("witnesses") found along the way give an inner interval, so
the distance from each outer endpoint to the nearest witness response bounds
what further splitting could still gain.

Only the observation enters: the simulated truth is never read here. All
arithmetic is float64 and the endpoints are not outward rounded.

An observation is a dict with the keys listed in `initialize`. A state is the
dict returned by `initialize`; `advance` splits until the state holds a given
number of sub-boxes ("leaves") or a stopping rule applies, and `snapshot`
turns a state into a report. The `deadline` argument is a callable that
raises `BudgetStop` when the caller's time limit is reached.
"""
from pathlib import Path
import copy,math,sys,time
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq
REPO=Path(__file__).resolve().parents[3];sys.path.insert(0,str(REPO/'src'))
from riscpool import identification as I
from riscpool import identification_reporting as R

# Raised by a deadline callback when the caller's time limit is reached.
class BudgetStop(RuntimeError):pass

# Fractions y at abundances xt for source fractions q (at abundances x) and
# scale a, with the scaled residual of the equation that was solved.
def physical(q,a,x,xt):
    """Solve the equilibrium equation directly for the free resource f (Brent's method)."""
    q=np.asarray(q);x=np.asarray(x);xt=np.asarray(xt)
    K=a*(1-q)/q;M=float(a+x@q)
    def fun(f):return float(f+xt@(f/(K+f))-M)
    f=brentq(fun,0.,M,xtol=np.nextafter(0.,1.),rtol=8*np.finfo(float).eps,maxiter=150)
    y=f/(K+f);res=abs(fun(f))/max(1.,M,float(xt.sum()))
    return y,dict(f=float(f),M=M,K=K.tolist(),scaled_residual=float(res))

# Lower and upper endpoint lists of a box report.
def bounds(result):return [t['lower'] for t in result['targets']],[t['upper'] for t in result['targets']]

# Accept (q,a) as a feasible point if q is in the box [l,u], a in the scale
# interval ab and the calibration response in ci, all within tolerance, and
# both equation residuals are small. Returns its responses, or None.
def check_witness(o,l,u,ab,ci,q,a,cfg):
    q=np.asarray(q,dtype=float);l=np.asarray(l);u=np.asarray(u);tol=cfg['witness_constraint_tolerance']
    if not np.isfinite(a) or a<ab[0]-tol or a>ab[1]+tol or np.any(q<l-tol) or np.any(q>u+tol):return None
    yc,pc=physical(q,a,o['x'],o['xcal']);yf,pf=physical(q,a,o['x'],o['xp']);c=float(yc[o['cal_target']])
    violation=max(0.,ci[0]-c,c-ci[1],float(np.max(l-q)),float(np.max(q-u)),ab[0]-a,a-ab[1])
    if violation>tol or max(pc['scaled_residual'],pf['scaled_residual'])>cfg['witness_residual_tolerance']:return None
    return dict(q=q.tolist(),a=float(a),calibration_response=c,future_response=yf[o['targets']].tolist(),calibration_physical=pc,future_physical=pf,constraint_violation=float(violation),verified_within_tolerance=True)

# Turn a candidate (q,a) in a leaf into a feasible point: keep it if it is
# already feasible, otherwise replace a by the scale at which the calibration
# response sits in the middle of the range reachable within ci.
def feasible_candidate(o,leaf,ci,q,a,cfg):
    q=np.asarray(q);l,u=np.asarray(leaf['l']),np.asarray(leaf['u']);ab=leaf['a'];t=o['cal_target']
    if np.any(q<l) or np.any(q>u):return None
    # Keep an extremizer of the box bound as it is if it already satisfies the calibration constraint.
    candidate=check_witness(o,l,u,ab,ci,q,a,cfg)
    if candidate:return candidate
    if np.array_equal(o['x'],o['xcal']):return None
    c0=physical(q,ab[0],o['x'],o['xcal'])[0][t];c1=physical(q,ab[1],o['x'],o['xcal'])[0][t]
    lo=max(ci[0],c0);hi=min(ci[1],c1)
    if lo>hi:return None
    c=float((lo+hi)/2);r=float((c/(1-c))/(q[t]/(1-q[t])))
    if not np.isfinite(r) or abs(r-1)<1e-13:return None
    # Closed-form scale for the chosen calibration response, then the direct checks.
    tr=r*q/(1-q+r*q);aa=float((np.dot(o['x'],q)-np.dot(o['xcal'],tr))/(r-1))
    if aa<ab[0] and ab[0]-aa<1e-9*max(1,ab[0]):aa=ab[0]
    if aa>ab[1] and aa-ab[1]<1e-9*max(1,ab[1]):aa=ab[1]
    return check_witness(o,l,u,ab,ci,q,aa,cfg)

# Record a feasible point wherever it extends the inner interval of a target.
def add_witness(st,w):
    if w is None:return
    st['witnesses_accepted']+=1
    for j,y in enumerate(w['future_response']):
        if st['wlow'][j] is None or y<st['wlow'][j]['future_response'][j]:st['wlow'][j]=w
        if st['whigh'][j] is None or y>st['whigh'][j]['future_response'][j]:st['whigh'][j]=w

# Candidates from one leaf: the extremizers of its box bounds and its midpoint
# (logit midpoint in q, geometric midpoint in a).
def collect_witnesses(o,st,leaf,result,cfg,deadline):
    candidates=[]
    for t in result.get('diagnostics',{}).get('targets',[]):
        for key in ['lower_witness','upper_witness']:
            w=t[key];candidates.append((w['q'],w['a']))
    q=expit((logit(leaf['l'])+logit(leaf['u']))/2)
    candidates.append((q,float(math.sqrt(leaf['a'][0]*leaf['a'][1]))))
    for q,a in candidates:
        deadline();st['witnesses_attempted']+=1
        try:w=feasible_candidate(o,leaf,st['ci'],q,a,cfg)
        except (I.NumericalFailure,ValueError,RuntimeError,OverflowError,FloatingPointError) as e:
            st['witness_failures']+=1;w=None
        add_witness(st,w)

# Outer interval per target: the union over leaves. An empty state has no
# interval; a fallback state reports the full range [0,1].
def intervals(st):
    if st['status']=='empty':return None,None
    if st['status']=='fallback':return [0.]*len(st['wlow']),[1.]*len(st['wlow'])
    if not st['leaves']:return None,None
    return np.min([l['lower'] for l in st['leaves']],axis=0).tolist(),np.max([l['upper'] for l in st['leaves']],axis=0).tolist()

# Per target, distance from each outer endpoint to the extreme witness response.
def gaps(st):
    lo,hi=intervals(st)
    if lo is None:return None,None
    if any(w is None for w in st['wlow']+st['whigh']):return None,None
    return [w['future_response'][j]-lo[j] for j,w in enumerate(st['wlow'])],[hi[j]-w['future_response'][j] for j,w in enumerate(st['whigh'])]

# Report of the current state: outer interval, rectangle ("baseline") interval,
# inner width, endpoint gaps and counters.
def snapshot(st,budget):
    lo,hi=intervals(st);gl,gu=gaps(st)
    blo,bhi=st['baseline_lower'],st['baseline_upper']
    win=None if gl is None else [st['whigh'][j]['future_response'][j]-st['wlow'][j]['future_response'][j] for j in range(len(gl))]
    return dict(budget=budget,status=st['status'],lower=lo,upper=hi,baseline_lower=blo,baseline_upper=bhi,
        inner_width=win,lower_endpoint_gap=gl,upper_endpoint_gap=gu,leaf_count=len(st['leaves']),splits=st['splits'],
        node_calculations=st['node_calculations'],discarded_children=st['discarded_children'],blocked_leaves=sum(l.get('blocked',False) for l in st['leaves']),
        unresolved_transactions=st['unresolved_transactions'],witnesses_attempted=st['witnesses_attempted'],witnesses_accepted=st['witnesses_accepted'],witness_failures=st['witness_failures'],
        stop_reason=st.get('stop_reason'),no_op=st['no_op'],no_op_contraction=st.get('no_op_contraction'),
        raw_nesting_discrepancy_max=st['raw_nesting_discrepancy_max'],baseline_match_max=st.get('baseline_match_max'),formal_outward_certificate=False)

# Build a leaf from a box report. A child is intersected with its parent's
# bounds; a child that exceeds them by more than the tolerance is an error.
def _leaf(ident,l,u,ab,result,parent=None,st=None,cfg=None):
    low,high=map(np.array,bounds(result))
    if parent is not None:
        raw=max(0.,float(np.max(np.asarray(parent['lower'])-low)),float(np.max(high-np.asarray(parent['upper']))))
        st['raw_nesting_discrepancy_max']=max(st['raw_nesting_discrepancy_max'],raw)
        if raw>cfg['nesting_discrepancy_tolerance']:raise I.NumericalFailure(f'raw child nesting discrepancy {raw}')
        low=np.maximum(low,parent['lower']);high=np.minimum(high,parent['upper'])
        if np.any(low>high):raise I.NumericalFailure('inconsistent inherited future bounds')
    return dict(id=ident,l=list(l),u=list(u),a=list(ab),lower=low.tolist(),upper=high.tolist(),blocked=False)

# Compute the calibrated rectangle for observation o and return the state with
# that single leaf. If the calibration abundances equal the source abundances
# the calibration readout constrains one source coordinate directly, and that
# coordinate of the box is intersected with the calibration interval.
def initialize(o,cfg,deadline=lambda:None):
    allowed={'id','fixture','replicate','sigma','factor','pattern','cal_target','targets','z','z_cal','a_bounds','x','xcal','xp','phase'}
    if set(o)-allowed:raise I.InvalidInput('hidden or unknown fields are not accepted by inference')
    deadline()
    res=R.report_calibrated(o['z'],o['sigma'],o['z_cal'],o['sigma'],o['x'],o['xcal'],o['xp'],o['a_bounds'],o['cal_target'],o['targets'],alpha_source=cfg['alpha_source'],alpha_calibration=cfg['alpha_calibration'])
    k=len(o['targets']);lo,hi=bounds(res)
    st=dict(status=res['status'],baseline_lower=lo,baseline_upper=hi,baseline_status=res['status'],leaves=[],wlow=[None]*k,whigh=[None]*k,
        witnesses_attempted=0,witnesses_accepted=0,witness_failures=0,splits=0,node_calculations=1,discarded_children=0,unresolved_transactions=0,
        raw_nesting_discrepancy_max=0.,next_id=1,no_op=bool(np.array_equal(o['x'],o['xcal'])),stop_reason=None,events=[])
    if res['status']!='interval':st['stop_reason']='baseline_'+res['status'];return st
    l=np.array(res['source_region']['lower']);u=np.array(res['source_region']['upper']);ab=[res['calibration']['lower'],res['calibration']['upper']]
    st.update(ci=[res['calibration_region']['lower'][0],res['calibration_region']['upper'][0]],original_l=l.tolist(),original_u=u.tolist())
    leaf=_leaf(0,l,u,ab,res);st['leaves']=[leaf]
    if st['no_op']:
        t=o['cal_target'];ll=l.copy();uu=u.copy();ll[t]=max(ll[t],st['ci'][0]);uu[t]=min(uu[t],st['ci'][1])
        if ll[t]>uu[t]:st.update(status='empty',leaves=[],stop_reason='no_op_incompatible');return st
        try:
            newer=R._checked_box(ll,uu,np.asarray(o['x']),np.asarray(o['xp']),ab,[0.,0.],o['targets'],'sharp')
            child=_leaf(0,ll,uu,ab,newer,leaf,st,cfg);st['leaves']=[child];res=newer;leaf=child
            st['no_op_contraction']={'source_coordinate':t,'before':[float(l[t]),float(u[t])],'after':[float(ll[t]),float(uu[t])]}
        except (I.NumericalFailure,I.InfeasibleRegion) as e:
            leaf['blocked']=True;st['unresolved_transactions']+=1;st['events'].append(dict(kind='no_op_unresolved',reason=str(e)))
    collect_witnesses(o,st,leaf,res,cfg,deadline)
    return st

# True if a recorded witness has its q inside the box [l,u].
def has_witness_in_box(st,l,u):
    return any(w is not None and np.all(np.asarray(w['q'])>=l) and np.all(np.asarray(w['q'])<=u) for w in st['wlow']+st['whigh'])

# Split leaves until the state has `budget` leaves, the endpoint gaps are
# within tolerance, or no leaf can be split. The leaf whose bounds extend
# furthest beyond the witness responses (the widest leaf while a witness is
# missing) is split at the logit midpoint of the coordinate with the largest
# logit span relative to the first box (the calibration coordinate counts four
# times). Both
# children are computed before the parent is replaced; if either fails the
# parent is kept and marked as blocked.
def advance(o,st,budget,cfg,deadline=lambda:None):
    if st['status']!='interval':return
    while len(st['leaves'])<budget:
        deadline();gl,gu=gaps(st)
        if gl is not None and max(gl+gu)<=cfg['endpoint_gap_tolerance'] and min(gl+gu)>=-cfg['witness_constraint_tolerance']:
            st['stop_reason']='endpoint_tolerance';return
        candidates=[l for l in st['leaves'] if not l['blocked']]
        if not candidates:st['stop_reason']='no_resolved_splittable_leaf';return
        def priority(l):
            if any(w is None for w in st['wlow']+st['whigh']):v=max(np.asarray(l['upper'])-l['lower'])
            else:v=max(max(st['wlow'][j]['future_response'][j]-l['lower'][j],l['upper'][j]-st['whigh'][j]['future_response'][j]) for j in range(len(o['targets'])))
            return (-float(v),l['id'])
        parent=min(candidates,key=priority);l=np.asarray(parent['l']);u=np.asarray(parent['u'])
        den=logit(st['original_u'])-logit(st['original_l']);span=logit(u)-logit(l);weights=np.ones(len(l));weights[o['cal_target']]=4.
        scores=np.divide(weights*span,den,out=np.zeros_like(span),where=den>0);j=int(np.argmax(scores));m=float(expit((logit(l[j])+logit(u[j]))/2))
        if not l[j]<m<u[j]:parent['blocked']=True;continue
        ul=u.copy();ul[j]=m;ll=l.copy();ll[j]=m;new=[];newresults=[];empties=0
        try:
            for cl,cu in [(l,ul),(ll,u)]:
                deadline();st['node_calculations']+=1
                cal=R.calibration_scale_box(cl,cu,o['x'],o['xcal'],parent['a'],o['cal_target'],st['ci'],log_tolerance=cfg['scale_log_tolerance'])
                if cal['status']=='empty':
                    if has_witness_in_box(st,cl,cu):raise I.NumericalFailure('empty child contradicts retained physical witness')
                    empties+=1;continue
                ab=[max(parent['a'][0],cal['lower']),min(parent['a'][1],cal['upper'])]
                if ab[0]>ab[1]:raise I.NumericalFailure('invalid inherited scale intersection')
                res=R._checked_box(cl,cu,np.asarray(o['x']),np.asarray(o['xp']),ab,[0.,0.],o['targets'],'sharp')
                leaf=_leaf(st['next_id']+len(new),cl,cu,ab,res,parent,st,cfg);new.append(leaf);newresults.append(res)
        except (I.NumericalFailure,I.InfeasibleRegion) as e:
            parent['blocked']=True;st['unresolved_transactions']+=1;st['events'].append(dict(kind='child_transaction_unresolved',parent=parent['id'],reason=str(e)));continue
        # Replace the parent only once both children are complete; collecting witnesses afterwards cannot undo it.
        st['leaves'].remove(parent);st['leaves'].extend(new);st['next_id']+=len(new);st['splits']+=1;st['discarded_children']+=empties
        if not st['leaves']:
            if any(w is not None for w in st['wlow']):raise RuntimeError('global empty region contradicts witness')
            st['status']='empty';st['stop_reason']='all_children_incompatible';return
        for leaf,res in zip(new,newresults):collect_witnesses(o,st,leaf,res,cfg,deadline)
    gl,gu=gaps(st)
    st['stop_reason']='endpoint_tolerance' if gl is not None and max(gl+gu)<=cfg['endpoint_gap_tolerance'] and min(gl+gu)>=-cfg['witness_constraint_tolerance'] else 'leaf_budget'

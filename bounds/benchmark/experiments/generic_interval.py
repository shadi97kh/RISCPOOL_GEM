"""Natural interval branch-and-bound in exact rational arithmetic.

`solve` bounds the future responses over the calibrated feasible set of a case
(source box times scale interval, restricted to points whose calibration
response lies in the calibration interval) without using any of the
closed-form extrema of the library. A leaf is a box in the source fractions and
the scale. On a leaf, the root of the equilibrium equation is enclosed by
bisection on its natural interval extension, which gives an enclosure of the
calibration response and of each target response. A leaf whose calibration
enclosure misses the calibration interval is discarded. The midpoint of every
retained leaf is tested as a feasible point, and the enclosures of the
responses at feasible points give the endpoint gaps. The retained leaf whose
enclosure extends furthest beyond those responses is split next, at the
midpoint of its relatively widest coordinate (the geometric midpoint for the
scale).

The input doubles are read as exact binary rationals and all arithmetic uses
`fractions.Fraction`, so the enclosures are rigorous for that input; the
reported float endpoints are rounded outward.
"""
from fractions import Fraction as F
import math,time
class Deadline(Exception):pass
def Q(x):return x if isinstance(x,F) else F(float(x))
def down(x):
 y=float(x)
 return math.nextafter(y,-math.inf) if F(y)>x else y
def up(x):
 y=float(x)
 return math.nextafter(y,math.inf) if F(y)<x else y
def tr(q,r):return r*q/(1-q+r*q)
def root_range(l,u,a,x,p,steps=36,check=lambda:None):
 # Natural interval extension of a(r-1)+sum p*T_r(q)-sum x*q, bisected for its sign change in r.
 bmin=sum(xx*qq for xx,qq in zip(x,l));bmax=sum(xx*qq for xx,qq in zip(x,u))
 hi=1+bmax/a[0]
 def h(r,upper):
  ar=[a[0]*(r-1),a[1]*(r-1)]
  return (max(ar) if upper else min(ar))+sum(pp*tr(qq,r) for pp,qq in zip(p,u if upper else l))-(bmin if upper else bmax)
 out=[]
 for upper in [True,False]:
  lo,rr=F(0),hi
  for _ in range(steps):
   check();m=(lo+rr)/2
   if h(m,upper)<0:lo=m
   else:rr=m
  out.append(lo if upper else rr)
 return out

def responses(l,u,a,x,p,targets,steps=36,check=lambda:None):
 rr=root_range(l,u,a,x,p,steps,check)
 return [tr(l[j],rr[0]) for j in targets],[tr(u[j],rr[1]) for j in targets]

def point_witness(q,a,x,xc,xp,ct,ci,targets,check=lambda:None):
 cl,cu=responses(q,q,[a,a],x,xc,[ct],46,check)
 if cl[0]<ci[0] or cu[0]>ci[1]:return None
 lo,hi=responses(q,q,[a,a],x,xp,targets,46,check)
 return {'q':q,'a':a,'calibration_interval':[cl[0],cu[0]],'lower':lo,'upper':hi}

def solve(case,wall_cap=3.,max_leaves=256,checkpoints=(.1,.5,2.),external_check=lambda:None):
 ncheck=len(case['l'])
 for key in ['l','u','x','xcal','xp']:
  if len(case[key])!=ncheck or not ncheck or any(not math.isfinite(float(v)) for v in case[key]):raise ValueError('Malformed vector '+key)
 if any(not 0<ll<=uu<1 for ll,uu in zip(case['l'],case['u'])):raise ValueError('Malformed source box')
 if len(case['a_bounds'])!=2 or not 0<case['a_bounds'][0]<=case['a_bounds'][1] or not all(math.isfinite(v) for v in case['a_bounds']):raise ValueError('Malformed scale')
 if any(v<0 for key in ['x','xp','xcal'] for v in case[key]) or any(c<x for c,x in zip(case['xcal'],case['x'])):raise ValueError('Invalid abundance/addition')
 if len(case['ci'])!=2 or not 0<case['ci'][0]<=case['ci'][1]<1:raise ValueError('Malformed calibration interval')
 if not case['targets'] or len(set(case['targets']))!=len(case['targets']) or any(type(j) is not int or not 0<=j<ncheck for j in case['targets']+[case['cal_target']]):raise ValueError('Malformed targets')
 if not math.isfinite(wall_cap) or wall_cap<=0 or type(max_leaves) is not int or max_leaves<1:raise ValueError('Invalid work cap')
 initialized=False
 start=time.perf_counter();end=start+wall_cap;cpu=time.process_time();targets=case['targets'];n=len(case['l']);count=0;pruned=0;splits=0;witnesses=[];trajectory=[];leaves=[];nextid=0
 l,u,x,xc,xp=[list(map(Q,case[k])) for k in ['l','u','x','xcal','xp']];ab=list(map(Q,case['a_bounds']));ci=list(map(Q,case['ci']));original=[u[i]-l[i] for i in range(n)];aspan=(math.log(float(ab[1]))-math.log(float(ab[0])));reason='leaf_budget'
 def check():
  external_check()
  if time.perf_counter()>=end:raise Deadline()
 def leaf(ll,uu,aa,parent=None):
  nonlocal count,pruned,nextid
  count+=1
  cl,cu=responses(ll,uu,aa,x,xc,[case['cal_target']],check=check)
  if cu[0]<ci[0] or cl[0]>ci[1]:pruned+=1;return None
  lo,hi=responses(ll,uu,aa,x,xp,targets,check=check)
  if parent:
   lo=[max(v,w) for v,w in zip(lo,parent['lower'])];hi=[min(v,w) for v,w in zip(hi,parent['upper'])]
  if any(v>w for v,w in zip(lo,hi)):raise ArithmeticError('Exact enclosure intersection inconsistent')
  node={'id':nextid,'l':ll,'u':uu,'a':aa,'lower':lo,'upper':hi};nextid+=1
  return node
 def collect(node):
  q=[(v+w)/2 for v,w in zip(node['l'],node['u'])];a=Q(math.sqrt(float(node['a'][0]*node['a'][1])))
  a=max(node['a'][0],min(node['a'][1],a))
  w=point_witness(q,a,x,xc,xp,case['cal_target'],ci,targets,check)
  if w:witnesses.append(w)
 def snapshot():
  if not leaves:return {'status':'empty','lower':None,'upper':None,'lower_endpoint_gap':None,'upper_endpoint_gap':None,'maximum_gap':None,'leaf_count':0,'elapsed_seconds':time.perf_counter()-start}
  lo=[min(b['lower'][j] for b in leaves) for j in range(len(targets))];hi=[max(b['upper'][j] for b in leaves) for j in range(len(targets))]
  gl=[min(w['upper'][j] for w in witnesses)-lo[j] for j in range(len(targets))] if witnesses else None
  gu=[hi[j]-max(w['lower'][j] for w in witnesses) for j in range(len(targets))] if witnesses else None
  return {'status':'interval','lower':list(map(down,lo)),'upper':list(map(up,hi)),'lower_endpoint_gap':list(map(up,gl)) if gl else None,'upper_endpoint_gap':list(map(up,gu)) if gu else None,'maximum_gap':up(max(gl+gu)) if gl else None,'leaf_count':len(leaves),'elapsed_seconds':time.perf_counter()-start}
 try:
  first=leaf(l,u,ab)
  initialized=True
  if first:leaves.append(first);collect(first)
  while leaves and len(leaves)<max_leaves:
   check();s=snapshot()
   if s['maximum_gap'] is not None and s['maximum_gap']<=1e-4:reason='strict_tolerance';break
   trajectory.append(s)
   def priority(b):
    if witnesses:return max(max(min(w['upper'][j] for w in witnesses)-b['lower'][j],b['upper'][j]-max(w['lower'][j] for w in witnesses)) for j in range(len(targets)))
    return max(v-w for v,w in zip(b['upper'],b['lower']))
   parent=max(leaves,key=lambda b:(priority(b),-b['id']))
   spans=[float((b-a)/d) if d else 0 for a,b,d in zip(parent['l'],parent['u'],original)]+[(math.log(float(parent['a'][1]))-math.log(float(parent['a'][0])))/aspan if aspan else 0]
   j=max(range(n+1),key=lambda k:(spans[k],-k))
   if spans[j]==0:reason='singleton_unresolved';break
   aa,bb=([*parent['l'],parent['a'][0]],[*parent['u'],parent['a'][1]])
   mid=(aa[j]+bb[j])/2 if j<n else Q(math.sqrt(float(aa[j]*bb[j])))
   if not aa[j]<mid<bb[j]:mid=(aa[j]+bb[j])/2
   left=bb.copy();left[j]=mid;right=aa.copy();right[j]=mid;children=[]
   # Replace the parent only after both children have been classified and enclosed.
   for low,high in [(aa,left),(right,bb)]:
    child=leaf(low[:n],high[:n],[low[n],high[n]],parent)
    if child:children.append(child)
   leaves.remove(parent);leaves.extend(children);splits+=1
   for child in children:collect(child)
  else:
   if not leaves:reason='incompatible_set'
 except Deadline:reason='time_cap'
 except (ArithmeticError,ValueError,OverflowError) as e:reason='numerical_refusal:'+str(e)
 if not initialized or (not leaves and reason.startswith('numerical_refusal')):
  # The first leaf was not completed: report the full range [0,1].
  result={'status':'numerical_refusal' if reason.startswith('numerical_refusal') else 'unresolved','lower':[0.]*len(targets),'upper':[1.]*len(targets),'lower_endpoint_gap':None,'upper_endpoint_gap':None,'maximum_gap':None,'leaf_count':0,'elapsed_seconds':time.perf_counter()-start}
 else:result=snapshot()
 result.update(method='C',stop_reason=reason,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,node_calculations=count,splits=splits,pruned_leaves=pruned,gap_type='exact-rational outer-to-certified-feasible-point enclosure',formal_outward_certificate=True,witness_count=len(witnesses),trajectory=trajectory)
 result['witnesses']=[{k:([str(v) for v in val] if isinstance(val,list) else str(val)) for k,val in w.items()} for w in witnesses]
 return result

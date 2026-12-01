"""Tests of riscpool.identification against the original mass-conservation
equation, solved here independently by bracketed root finding, and of the
boundary and failure cases of each result."""
import math,sys,unittest
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import mpmath as mp
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from riscpool import identification as I

COUNTEREXAMPLES={}

def physical(K,xp,M,beta):
    f=brentq(lambda f:(1+beta)*f+sum(xp*f/(K+f))-M,0,M/(1+beta),xtol=1e-14,rtol=1e-14)
    return f,f/(K+f)

class ScientificTests(unittest.TestCase):
    def test_original_equation(self):
        rng=np.random.default_rng(410)
        self.errors=[]
        for n in [1,3,10,100]:
            for _ in range(10):
                f0=float(np.exp(rng.normal()));K=np.exp(rng.normal(size=n));x=rng.uniform(.1,4,n);xp=x*rng.uniform(.1,3,n);beta=.3
                q=f0/(K+f0);M=(1+beta)*f0+x@q;a=(1+beta)*f0
                f,out=physical(K,xp,M,beta);red=I.solve_shift(q,x,xp,a)
                self.assertLess(np.max(abs(out-np.array(red['response']))),1e-8)
        f,out=physical(np.array([.1,2,8]),np.array([4,8,3]),5,.2)
        self.assertAlmostEqual(f,.3741258860957052,places=12)
    def test_exact_boundaries(self):
        q=np.array([.25,.5]);x=np.array([2.,1.])
        self.assertEqual(I.identified_set_exact(q,x,x)['lower'],1.)
        self.assertEqual(I.identified_set_exact(q,x,[4,0])['upper'],1.) # balanced
        for xp in [[0,0],[.5,.5]]: # sum xp <= B0; includes equality
            out=I.identified_set_exact(q,x,xp);self.assertTrue(math.isinf(out['upper']));self.assertEqual(out['attained'],[False,False])
        out=I.identified_set_exact(q,x,x*2);self.assertLess(out['lower'],1);self.assertEqual(out['upper'],1)
        rs=[I.solve_shift(q,x,x*2,a)['r'] for a in [1e-7,1e-4,1,1e4,1e7]]
        self.assertTrue(np.all(np.diff(rs)>0));self.assertLess(rs[-1],1)
        self.assertLess(abs(rs[0]-out['lower']),1e-6)
        self.assertGreater(rs[0],out['lower'])
        I.solve_shift([.2],[0],[1],1) # absent target conditional on independently supplied q
        I.solve_shift([.2],[1],[0],1)
    def test_equivalent_baselines(self):
        q=np.array([.2,.7]);x=np.array([2.,4.]);xp=x*2;responses=[]
        for a in [.01,1,100]:
            w=I.reconstruct_witness(q,x,xp,a,beta=.7)
            np.testing.assert_allclose(w['f0']/(np.array(w['K'])+w['f0']),q,atol=1e-14)
            self.assertLess(max(abs(np.array(w['physical_residuals']))),1e-9)
            responses.append(w['response'][0])
        self.assertGreater(np.ptp(responses),.02)
    def test_corner_failure(self):
        out=I.residual_envelopes(4,[.1],[.9],[1],[1],[1,1])
        q=out['maximum_witness']['q'][0]
        self.assertAlmostEqual(q,1/3,places=12)
        corner=max(I.transport(.1,4)-.1,I.transport(.9,4)-.9)+3
        self.assertGreater(out['maximum'],corner+.1)
        COUNTEREXAMPLES['corner_only']={'r':4,'q_interval':[.1,.9],'x':1,'xp':1,'stationary_q':q,'true_Hmax':out['maximum'],'corner_Hmax':float(corner)}
    def test_witnesses_and_nesting(self):
        rng=np.random.default_rng(411)
        for n in [1,3,10]:
            for _ in range(8):
                l=rng.uniform(.1,.4,n);u=l+.35;x=rng.uniform(0,3,n);xp=rng.uniform(0,4,n);ab=[.2,5];db=[-.01,.2]
                b=I.shift_bounds_box(l,u,x,xp,ab,db);resp=I.response_bounds_box(l,u,x,xp,ab,db,list(range(min(n,5))))
                for side in ['lower','upper']:
                    w=b[side+'_witness'];pw=I.reconstruct_witness(x=x,xp=xp,beta=.5,**w)
                    f,out=physical(np.array(pw['K']),xp,pw['post_pool'],.5)
                    self.assertLess(abs(f/pw['f0']-b[side]),1e-8)
                    for row in resp['targets']:
                        w=row[side+'_witness'];pw=I.reconstruct_witness(x=x,xp=xp,beta=.5,**w)
                        f,out=physical(np.array(pw['K']),xp,pw['post_pool'],.5)
                        self.assertLess(abs(out[row['target_index']]-row[side]),1e-8)
                small=I.shift_bounds_box(l+.05,u-.05,x,xp,[.3,4],[0,.1])
                self.assertGreaterEqual(small['lower']+1e-9,b['lower']);self.assertLessEqual(small['upper']-1e-9,b['upper'])
    def test_response_derivative_not_change(self):
        q=np.array([.3,.6]);x=np.array([1.,2.]);xp=np.array([2.,1.]);a=.4
        r=I.solve_shift(q,x,xp,a)['r'];d=1+(r-1)*q;u=q*(1-q)/d**2;v=r/d**2;den=a+xp@u
        for i in range(2):
            analytical=(v[i]*(a+xp@u-xp[i]*u[i])+x[i]*u[i])/den
            ql=q.copy();qu=q.copy();ql[i]-=1e-6;qu[i]+=1e-6
            fd=(I.solve_shift(qu,x,xp,a)['response'][i]-I.solve_shift(ql,x,xp,a)['response'][i])/2e-6
            self.assertGreater(analytical,0);self.assertAlmostEqual(analytical,fd,places=7)
        low=I.solve_shift([.3],[1],[2],.01)['response'][0]-.3
        high=I.solve_shift([.6],[1],[2],.01)['response'][0]-.6
        self.assertLess(high,low)
        COUNTEREXAMPLES['change_not_response_monotonicity']={'x':1,'xp':2,'a':.01,'q':[.3,.6],'change':[low,high]}
    def test_scale_and_zeros(self):
        args=([.2,.4],[.6,.8],np.array([0.,3.]),np.array([2.,0.]))
        b=I.shift_bounds_box(*args,[.2,3],[-.01,.1])
        for s in [1e-12,1e12]:
            c=I.shift_bounds_box(args[0],args[1],args[2]*s,args[3]*s,np.array([.2,3])*s,np.array([-.01,.1])*s)
            np.testing.assert_allclose([b['lower'],b['upper']],[c['lower'],c['upper']],rtol=1e-9)
    def test_calibration(self):
        q=np.array([.2,.6]);x=np.array([2.,3.]);a=.7
        for mult in [.5,2,1+1e-5,1-1e-5]:
            cal=I.solve_shift(q,x,x*mult,a)['response'][0];out=I.calibrate_exact(q,x,x*mult,0,cal)
            self.assertEqual(out['status'],'identified');self.assertAlmostEqual(out['a'],a,places=6)
        self.assertEqual(I.calibrate_exact(q,x,x,0,.2)['status'],'uninformative')
        self.assertEqual(I.calibrate_exact(q,x,x*2,0,.2)['status'],'empty')
        self.assertEqual(I.calibrate_exact(q,x,x*2,0,.3)['status'],'empty')
        ci=I.calibrate_interval(q,x,x*2,0,[.15,.21]);self.assertTrue(math.isinf(ci['upper']))
        ci=I.calibrate_interval(q,x,x,0,[.19,.21]);self.assertEqual(ci['status'],'uninformative')
        ci=I.calibrate_interval(q,x,x,0,[.3,.4]);self.assertEqual(ci['status'],'empty')
        y=I.solve_shift(q,x,x*2,a)['response'][0]
        ci=I.calibrate_interval(q,x,x*2,0,[y-.001,y+.001]);self.assertLess(ci['lower'],a);self.assertGreater(ci['upper'],a)
    def test_drift_nonidentification(self):
        q=np.array([.2,.6]);x=np.array([2.,3.]);xp=x*2;a=.7
        for r in [.01,.5,1,3,100]:
            delta=a*(r-1)+xp@I.transport(q,r)-x@q
            rr=I.solve_shift(q,x,xp,a,delta)['r'];self.assertAlmostEqual(rr,r,places=8)
    def test_invalid_numerics(self):
        for q in [[0],[1],[np.nan],[np.inf],[],[[.2]]]:
            with self.assertRaises(I.InvalidInput):I.solve_shift(q,[1],[1],1)
        with self.assertRaises(I.InvalidInput):I.solve_shift([.2,.3],[1],[1],1)
        with self.assertRaises(I.InfeasibleRegion):I.shift_bounds_box([.1],[.2],[1],[1],[.01,1],[-1,1])
        with self.assertRaises(I.InvalidInput):I.shift_bounds_box([.3],[.2],[1],[1],[.01,1])
        with self.assertRaises(I.NumericalFailure):I.simultaneous_logit_intervals([1000],.1)
        with self.assertRaises(I.NumericalFailure):I._root(lambda r:r-100,1,max_bracket=1)
        with self.assertRaises(I.InfeasibleRegion):I.solve_shift([.2],[1],[1],1,-2)
    def test_near_one_and_high_precision(self):
        for r in [0.,1.,1-1e-10,1+1e-10]:
            e=I.residual_envelopes(r,[.1,.2],[.8,.9],[1,0],[1,2],[.1,2]);self.assertLessEqual(e['minimum'],e['maximum'])
        mp.mp.dps=70
        q=[1e-9,.99999999];x=[1e3,1e-3];xp=[1e2,3e-3];a=1e-5
        r=I.solve_shift(q,x,xp,a)['r']
        mq=list(map(mp.mpf,map(str,q)));mx=list(map(mp.mpf,map(str,x)));mpx=list(map(mp.mpf,map(str,xp)));ma=mp.mpf(str(a))
        h=lambda z:ma*(z-1)+sum(p*z*t/(1-t+z*t)-s*t for t,s,p in zip(mq,mx,mpx))
        lo=mp.mpf(0);hi=mp.mpf(1)
        while h(hi)<0:hi*=2
        for _ in range(260):
            mid=(lo+hi)/2
            if h(mid)<0:lo=mid
            else:hi=mid
        self.assertLess(abs(r-float((lo+hi)/2))/float((lo+hi)/2),1e-8)
    def test_observation_and_decision(self):
        out=I.simultaneous_logit_intervals([0,1],.2);self.assertEqual(len(out['lower']),2)
        dec=I.certify_response_threshold({'lower':.5,'upper':.8},.5)[0]
        self.assertEqual(dec['decision'],'undetermined') # rounding guard
        self.assertEqual(I.certify_response_threshold({'lower':.6,'upper':.8},.5)[0]['decision'],'above')

if __name__=='__main__':unittest.main()

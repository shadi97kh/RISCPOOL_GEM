"""Tests of the reporting rule and of the noisy-source calibration."""
import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.special import logit
from scipy.optimize import brentq, minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from riscpool import identification as I
from riscpool import identification_reporting as R

class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.q=np.array([.2,.5,.7]);self.x=np.array([2.,3.,1.]);self.xp=self.x*np.array([2.,.5,1.]);self.ab=[.01,10.]
    def test_valid_and_original_equation(self):
        r=R.report_response(logit(self.q),.1,self.x,self.xp,self.ab,targets=[0,2])
        self.assertEqual(r['status'],'interval')
        for row in r['diagnostics']['targets']:
            for side in ['lower','upper']:
                w=row[side+'_witness'];q=np.array(w['q']);a=w['a'];K=a*(1-q)/q;M=a+self.x@q
                f=brentq(lambda f:f+self.xp@(f/(K+f))-M,0,M,xtol=1e-13)
                self.assertAlmostEqual(f/(K[row['target_index']]+f),row[side],places=8)
    def test_fallback_admissibility(self):
        r=R.report_response(logit(self.q),.1,self.x,self.xp,self.ab,[-100,0],targets=[0])
        self.assertEqual(r['status'],'fallback');self.assertEqual(r['targets'][0]['upper'],1)
        self.assertTrue(all(x['decision']=='undetermined' for x in R.threshold_decisions(r)))
    def test_saturation(self):
        self.assertEqual(R.report_response([800]*3,.1,self.x,self.xp,self.ab)['status'],'fallback')
    def test_malformed(self):
        for kw in [{'z':[0,0]},{'z':[0,np.nan,0]},{'sigma':-1},{'sigma':0},{'mass_units':'fraction'},{'targets':[4]}]:
            args=dict(z=logit(self.q),sigma=.1,x=self.x,xp=self.xp,a_bounds=self.ab);args.update(kw)
            with self.assertRaises(I.InvalidInput):R.report_response(**args)
    def test_programming_error_propagates(self):
        with patch.object(I,'response_bounds_box',side_effect=RuntimeError('programming defect')):
            with self.assertRaisesRegex(RuntimeError,'programming defect'):R.report_response(logit(self.q),.1,self.x,self.xp,self.ab)
    def test_numerical_error_falls_back(self):
        with patch.object(I,'response_bounds_box',side_effect=I.NumericalFailure('refusal')):
            self.assertEqual(R.report_response(logit(self.q),.1,self.x,self.xp,self.ab)['status'],'fallback')
    def test_noop_and_empty(self):
        l,u=self.q-.01,self.q+.01
        a=R.calibration_scale_box(l,u,self.x,self.x,self.ab,0,[.19,.21]);self.assertEqual(a['external_boundary'],[True,True])
        self.assertEqual(R.calibration_scale_box(l,u,self.x,self.x,self.ab,0,[.5,.6])['status'],'empty')
    def test_mixed_rejected(self):
        with self.assertRaises(I.InvalidInput):R.calibration_scale_box(self.q,self.q,self.x,self.xp,self.ab,0,[.1,.2])
    def test_monotonic_envelopes(self):
        lo=[];hi=[]
        for a in np.geomspace(*self.ab,12):
            r=I.response_bounds_box(self.q-.03,self.q+.03,self.x,self.x*2,[a,a],targets=[0])['targets'][0];lo.append(r['lower']);hi.append(r['upper'])
        self.assertTrue(np.all(np.diff(lo)>0));self.assertTrue(np.all(np.diff(hi)>0))
    def test_true_calibration_and_independent_search(self):
        l,u=self.q-.02,self.q+.02;xc=self.x*3;a=.6
        K=a*(1-self.q)/self.q;M=a+self.x@self.q
        f=brentq(lambda f:f+xc@(f/(K+f))-M,0,M,xtol=1e-13);ci=[f/(K[0]+f)-.002,f/(K[0]+f)+.002]
        cal=R.calibration_scale_box(l,u,self.x,xc,self.ab,0,ci)
        self.assertLessEqual(cal['lower'],a);self.assertGreaterEqual(cal['upper'],a)
        # Direct optimization in q,a and original free-pool f coordinates.
        endpoints=[]
        def con(t):
            q=t[:3];aa=t[3];ff=t[4];kk=aa*(1-q)/q
            return ff+xc@(ff/(kk+ff))-(aa+self.x@q)
        def response(t):
            kk=t[3]*(1-t[:3])/t[:3];return t[4]/(kk[0]+t[4])
        cons=[{'type':'eq','fun':con},{'type':'ineq','fun':lambda t:response(t)-ci[0]},{'type':'ineq','fun':lambda t:ci[1]-response(t)}]
        for sign in [1,-1]:
            fit=minimize(lambda t:sign*t[3],np.r_[self.q,a,f],bounds=list(zip(l,u))+[tuple(self.ab),(1e-8,20)],constraints=cons,method='SLSQP',options={'ftol':1e-11,'maxiter':500})
            self.assertTrue(fit.success);endpoints.append(fit.x[3])
        self.assertLess(abs(cal['lower']-endpoints[0]),2e-5);self.assertLess(abs(cal['upper']-endpoints[1]),2e-5)

if __name__=='__main__':unittest.main(verbosity=2)

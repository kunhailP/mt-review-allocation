import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from joint import forecast,second_order
from audit import sample,Z
from reflection import reflect

class JointTheory(unittest.TestCase):
    def test_against_conditional_integral(self):
        for h,r in [(0.,.2),(.5,.08),(1.,.3),(2.,.65),(3.,.85)]:
            s=np.sqrt(1-r*r)
            a=h-Z
            b=h/s-Z
            # Human standardized error given assisted standardized error x.
            joint=quad(lambda x: ndtr((a-s*x)/r)*np.exp(-x*x/2)/np.sqrt(2*np.pi),-np.inf,b)[0]
            n,g,u=forecast(h,r)
            self.assertAlmostEqual(n,ndtr(b)-ndtr(a))
            self.assertAlmostEqual(g,ndtr(b)+ndtr(a)-2*joint,places=6)
            self.assertGreaterEqual(g,n)
            self.assertGreaterEqual(u,g)
    def test_small_correlation(self):
        h=1.8
        phi=np.exp(-.5*(h-Z)**2)/np.sqrt(2*np.pi)
        n,g,_=forecast(h,.0001)
        self.assertAlmostEqual(n/1e-8,h*phi/2,places=6)
        self.assertAlmostEqual(g/1e-4,np.sqrt(2/np.pi)*phi,places=6)
        self.assertEqual(forecast(0.,.5)[0],0.)
        self.assertGreater(forecast(0.,.5)[1],0.)
        self.assertEqual(forecast(1.,0.)[1],0.)
    def test_same_pilot(self):
        rng=np.random.default_rng(101)
        v=rng.uniform(-1,1,(2,140))
        k,p,f=sample(v,230,75,50,rng)
        u=second_order(p,k,rng)
        np.testing.assert_array_equal(np.sort(p,axis=1),np.sort(u,axis=1))
        self.assertTrue(((p==u)|(np.arange(140)>=k[:,None])).all())
        self.assertFalse((p==u).all())
        sign,truth,est,sd=reflect(v,230,k,p,f)
        np.testing.assert_allclose(sd,sd[::-1],atol=1e-12)
        np.testing.assert_allclose(est[0]+est[-1],2*est[2],atol=1e-12)
    def test_independent_implementations(self):
        d=pd.read_csv('results/joint.csv').query('rule=="nominal" & method=="COMET" & group=="primary"')
        c=pd.read_csv('results/curves.csv.gz').query('method=="COMET" & budget==50 & eps>0')
        a=d.merge(c,on=['key','eps'],validate='1:1')
        self.assertEqual(len(a),330)
        for x,y in [('added','add'),('lost','lose'),('wm','wrong'),('qm','correct')]:
            np.testing.assert_allclose(a[x],a[y],atol=1e-9)
    def test_replication_and_pilot(self):
        d=pd.read_csv('results/joint.csv').query('rule=="nominal" & method=="COMET" & group=="replication"')
        self.assertEqual((len(d),d.panel.nunique(),d.key.nunique()),(180,6,90))
        self.assertAlmostEqual(d.gross.mean(),.036427,places=6)
        self.assertAlmostEqual(d.net.mean(),.009371,places=6)
        self.assertGreater(d.gross.corr(d.pred_gross,method='spearman'),.98)
        j=pd.read_csv('results/joint_summary.csv').query('rule=="nominal" & method=="COMET"')
        p=pd.read_csv('results/pilot.csv').query('eps=="all" & score=="gross"')
        np.testing.assert_allclose(p.rate,j.gross)
        np.testing.assert_allclose(p.net,j.net)

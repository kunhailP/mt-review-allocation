import itertools
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from audit import sample, simulate, actions, Z
from betting import bet
from summarize import crossing
from geometry import ideal

class Mechanics(unittest.TestCase):
    def test_manual_difference_estimator(self):
        # Reconstruct each estimate directly on raw, centered observations.
        N, M, pilot, trials=72,45,17,31
        v=np.random.default_rng(17).uniform(-1,1,(4,M))
        v[2]=v[0]*.7+v[2]*.3
        rng=lambda:np.random.default_rng(33)
        k,p,fair=sample(v,N,trials,pilot,rng())
        a=simulate(v,N,pilot,trials,rng(),np.array([10,100]))
        np.testing.assert_allclose(a['est'][:,:,-1],v[0].sum()/N)
        np.testing.assert_allclose(a['se'][:,:,-1],0)
        for t in range(trials):
            R=M-k[t]
            y,x=v[[0,2]][:,p[t]]
            l=k[t]+10
            self.assertEqual(a['sign'][t,0],-np.sign(y[:k[t]].sum()))
            self.assertEqual(a['cost'][t,0],pilot+k[t]+20)
            for method,stop in [(0,0),(2,l),(4,k[t])]:
                slope=max(0,np.polyfit(x[:stop],y[:stop],1)[0]) if stop else 0.
                resid=y[k[t]:l]-slope*x[k[t]:l]
                mu=(y[:k[t]].sum()+R*resid.mean()+slope*x[k[t]:].sum())/N
                se=R/N*np.sqrt((1-10/R)*resid.var(ddof=1)/10)
                self.assertAlmostEqual(mu,a['est'][method,t,0])
                self.assertAlmostEqual(se,a['se'][method,t,0])
        b=simulate(-v,N,pilot,trials,rng(),np.array([10,100]))
        np.testing.assert_array_equal(actions(a,.01)['issue'],actions(b,.01)['issue'])
        for r in [a,b]:
            bad=actions(r,0,stress=True)
            self.assertFalse(bad['correct'].any())
            self.assertFalse(bad['issue'][:,:,-1].any())
            self.assertTrue(bad['wrong'].any())
    def test_degenerate_pilot_and_census(self):
        a=simulate(np.zeros((4,5)),60,50,80,np.random.default_rng(101))
        self.assertTrue(a['tie'].all() and a['census'].all())
        self.assertEqual(set(a['sign'].ravel()),{-1,1})
        self.assertTrue(actions(a,.01)['correct'].all())
    def test_crossing(self):
        a=np.array([[.51,.4,.6],[.1,.2,.3]])
        x=np.array([[10,20,30]]*2)
        np.testing.assert_allclose(crossing(a,x),[10,np.nan])
        np.testing.assert_allclose(crossing(np.minimum.accumulate(a[:,::-1],1)[:,::-1],x),[25,np.nan])
    def test_gaussian_peak(self):
        r=.4
        a=1/np.sqrt(1-r*r)
        peak=max(np.roots([a*a-1,-2*Z*(a-1),-2*np.log(a)]))
        v=ideal(np.array([-1,0,peak-.01,peak,peak+.01,50]),r)
        self.assertEqual(v.argmax(),3)
        np.testing.assert_allclose(v[[0,1,-1]],0.)
    def test_bet_all_orders_under_null(self):
        n=7
        idx=np.array(list(itertools.permutations(range(n))))
        B=len(idx)
        y=np.array([1.,1.,1.,1.,-1.,-1.,-1.])
        R=np.full(B,n)
        p=np.zeros((B,1))
        for x in [y*.1,-y*.1,np.linspace(-.1,.1,n)]:
            total=np.full_like(p,x.sum())
            for b in range(1,n+1):
                obs=idx[:,:b]
                acts=bet(y[obs],x[obs],p,total,R,n,.14)
                self.assertLessEqual(acts.mean(1).max(),.1)
                if b==n:
                    self.assertFalse(acts.any())
                    self.assertTrue(bet(y[obs],x[obs],p,total,R,n,.15).all())

class Manuscript(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=pd.read_csv('results/curves.csv.gz')
    def test_matched_accounting(self):
        t=self.c
        self.assertEqual(len(t),330*3*17*6)
        self.assertTrue((t[t.eps==0].correct==0).all())
        np.testing.assert_allclose(t.correct+t.wrong,t.issue,atol=2e-9)
        b=t[t.method=='human']
        w=t.merge(b,on=['key','budget','eps'],suffixes=('','_h'),validate='m:1')
        np.testing.assert_allclose(w.cost,w.cost_h)
        np.testing.assert_allclose(w.correct-w.correct_h,w['add']-w.lose,atol=2e-9)
        np.testing.assert_allclose(w.wrong-w.wrong_h,w.w_add-w.w_lose,atol=2e-9)
        self.assertEqual(t.query('budget == 2000').wrong.sum(),0)
    def test_main_claims(self):
        x=pd.read_csv('results/crossings.csv').query('menu=="mqm" and method=="COMET"')
        self.assertEqual((len(x),x.both.sum(),(x.both & x.risk).sum()),(330,246,125))
        self.assertTrue((x.loc[x.both,'gain50']==0).all())
        m=self.c.query('budget==50 and method=="COMET"')
        w=x.merge(m,on=['key','eps'],validate='1:1')
        self.assertAlmostEqual((w['add']-w.lose)[w.both].mean(),.010061,places=5)
        self.assertAlmostEqual((w['add']-w.lose).mean(),.01054394,places=7)
        g=pd.read_csv('results/geometry.csv')
        self.assertAlmostEqual(g.ideal.corr(g.net,method='spearman'),.9003,places=3)
        self.assertAlmostEqual(g.r2.corr(g.net,method='spearman'),.6697,places=3)
        z=pd.read_csv('results/finite.csv').query('scope=="natural" and method=="COMET"')
        self.assertAlmostEqual(z.delta_correct.item(),-.01508485,places=7)
    def test_archive(self):
        a=pd.read_csv('results/legacy.csv')
        self.assertEqual((len(a),a.informative.sum()),(60,26))
        np.testing.assert_allclose(a[a.informative & a.risk].save_restricted,0,atol=1e-10)
    def test_diagnostic_reproduces_natural_arm(self):
        d=pd.read_csv('results/diagnostic.csv').query('cohort=="all" and rule=="nominal"')
        t=pd.read_csv('results/matched.csv').query('category=="all" and scope=="natural" and menu=="mqm" and budget==50')
        a=d.merge(t,on='method',suffixes=('','_audit'))
        self.assertEqual(len(a),5)
        np.testing.assert_allclose(a.net,a.net_audit,atol=2e-10)
        np.testing.assert_allclose(a.net,a.point+a.margin,atol=2e-10)

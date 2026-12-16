import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from joint import estimates
from recheck import rank_hits
from small_queue import select
from followup import human_upper
from audit import Z

class ReviewTests(unittest.TestCase):
    def test_budget_and_ties(self):
        a=np.array([5.,1.,5.,4.,7.])
        active=np.array([True,True,True,True,False])
        ks=np.arange(5)
        sel=select(a[None,:],active[None,:],ks[None,:])[0]
        np.testing.assert_allclose(sel[1],[.5,0,.5,0,0])
        np.testing.assert_allclose(sel[-1],active)
        w=np.array([True,True,False,False,True])
        np.testing.assert_allclose(sel@w,rank_hits(a[active],w[active],ks))
        self.assertEqual(select(a[None,:],np.zeros((1,5),bool),np.array([[0]])).sum(),0)
    def test_shift_invariance_and_reversal(self):
        rng=np.random.default_rng(4021)
        v=rng.normal(size=(2,170))
        v[1]+=.6*v[0]+1
        k=rng.integers(20,50,size=30)
        p=np.array([rng.permutation(170) for _ in k])
        u=v.copy()
        u[1]-=2*u[1].mean()
        self.assertAlmostEqual(u[1].mean(),-v[1].mean())
        before=estimates(v,k,p,200)
        after=estimates(u,k,p,200)
        for a,b in zip(before,after):
            np.testing.assert_allclose(a,b,atol=1e-11)
        py,e,s=before
        direction=-np.sign(py)
        np.testing.assert_allclose(human_upper(v[0],p,k,200,direction,50),direction*e[0]+Z*s[0])
        np.testing.assert_allclose(human_upper(v[0],p,k,200,direction,200),direction*v[0].sum()/200)

    def test_transfer_identities(self):
        d=pd.read_csv('results/transfer.csv')
        self.assertTrue((d.local_hits<=d.local_max).all())
        self.assertTrue((d.pool_hits<=d.pool_max).all())
        self.assertTrue((d.local_max<=d.pool_max).all())
        ref=d.query('method=="COMET_bound"')
        np.testing.assert_array_equal(ref.disputed_errors,ref.pool_hits)
        np.testing.assert_array_equal(ref.local_hits,ref.pool_hits)
        x=d.query('group=="WMT22-25" & menu=="mqm" & method=="COMET_sign"').iloc[0]
        self.assertEqual(tuple(x[['errors','capacity','disputed_errors','local_max','local_hits','pool_hits']]),(4758,26677,712,1343,962,1062))
    def test_matched_second_look(self):
        d=pd.read_csv('results/transfer.csv')
        ref=d[d.method=='COMET_bound']
        for col in ['wrong_deferred','good_deferred','extra_pairs']:
            np.testing.assert_allclose(ref['local_'+col],ref['pool_'+col])
        for k in ['local_', 'pool_']:
            self.assertTrue((d[k+'wrong_deferred']<=d[k+'hits']+1e-9).all())
            self.assertTrue((d[k+'good_deferred']+d[k+'hits']<=d.capacity+1e-9).all())
            self.assertTrue((d[k+'extra_pairs']<=50*d.capacity+1e-9).all())
    def test_random_review(self):
        a=np.array([[1,0,1,1],[0,1,0,1]],bool)
        p=select(np.zeros_like(a,dtype=float),a,np.array([[2],[1]]))[:,0]
        np.testing.assert_allclose(p,a*np.array([[2/3],[.5]]))
        d=pd.read_csv('results/transfer.csv')
        self.assertGreater(len(d[d.method=='random']),0)
    def test_followup(self):
        d=pd.read_csv('results/followup_batches.csv.gz')
        self.assertEqual(d.panel.nunique(),19)
        self.assertTrue((d.removed_wrong<=d.retrieved+1e-10).all())
        self.assertTrue((d.removed_good+d.retrieved<=d.review+1e-10).all())
        self.assertTrue((d.extra_pairs<=50*d.review+1e-10).all())
        self.assertTrue((d.max_at_disputes+d.no_dispute_errors<=d.wrong).all())
        self.assertTrue((d.matched_hits<=d.max_at_disputes+1e-10).all())
        self.assertTrue((d.retrieved<=d.possible_one+1e-10).all())
        self.assertTrue((d.groupby(['menu','panel','block','eps']).review.nunique()==1).all())
    def test_queue_agreement(self):
        d=pd.read_csv('results/recheck.csv').query('menu=="mqm" & budget=="disagree"')
        q=pd.read_csv('results/queues.csv').query('metric!="chrF" & budget=="disagree"')
        x=d.merge(q,on=['group','direction','metric'],validate='1:1')
        self.assertEqual(len(x),8)
        for k in ['wrong','approved','review','second']:
            np.testing.assert_allclose(x[k+'_x'],x[k+'_y'])
    def test_mask_record(self):
        import hashlib,json
        key=Path('docs/label-map.json').read_bytes()
        self.assertIn(hashlib.sha256(key).hexdigest(),Path('docs/masked-reading.md').read_text())
        a=pd.read_csv('docs/masked-reading.csv')
        b=pd.read_csv('results/recheck.csv').query('menu=="mqm" & metric=="COMET" & budget=="disagree"')
        x=a.merge(b,on=['group','direction'],validate='1:1')
        for label,name in json.loads(key).items():
            np.testing.assert_allclose(x[label],100*x['recall_'+name],atol=.000051)

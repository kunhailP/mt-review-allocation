"""Checks on the two budgets, panel normalization and second-look comparisons."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from allocation import normalize, weights, contrast


class AllocationTests(unittest.TestCase):
    def test_ties_and_empty_directions(self):
        # A uniform nonempty direction has mass 1/2 even when it has two ties.
        x = np.array([[[4., 4.], [5., -1.], [9., 9.]]])
        ok = np.array([[[1,1],[1,0],[0,0]]],bool)
        first, local, one, pooled = weights(x,ok,np.array([[1,0,0]]))
        np.testing.assert_allclose(first,[[[.25,.25],[.5,0],[0,0]]])
        np.testing.assert_allclose(one,[[[0,0],[1,0],[0,0]]])
        np.testing.assert_allclose(pooled,one)
        np.testing.assert_allclose(local,[[[.5,.5],[0,0],[0,0]]])

    def test_symmetric_scale(self):
        x = np.array([[-3.,0.,1.],[0.,0.,0.]])
        z,p = normalize(x)
        zz,pp = normalize(-2*x)
        np.testing.assert_allclose(z,-zz)
        np.testing.assert_allclose(p,1-pp)
        np.testing.assert_allclose(z[1],0)
        np.testing.assert_allclose(p[1],.5)
        np.testing.assert_allclose(p[0],[1/12,.5,9/12])

    def test_ceilings(self):
        d = pd.read_csv('results/ceilings.csv')
        np.testing.assert_array_equal(d.errors-d.hits,d.rerank+d.reallocate+d.residual)
        self.assertTrue((d.no_slots<=d.residual).all())
        x = d.set_index('period').loc['22-25']
        self.assertEqual(tuple(x[['rerank','reallocate','residual','no_slots']]),(631,857,2558,2314))

    def test_replay_and_pair_aggregation(self):
        d = pd.read_csv('results/allocation_panels.csv').set_index(['panel','method'])
        p = pd.read_csv('results/allocation_pairs.csv').groupby(['panel','method'])
        self.assertTrue((p.pair.nunique()==15).all())
        for field, summary in [('pooled_slots','assigned'),('pooled_hits','pooled'),
                               ('one_slots','one_slots'),('one_hits','single'),('errors','errors')]:
            v = p[field].sum()
            np.testing.assert_allclose(v, d.loc[v.index,summary],atol=1e-7)
        for metric in ('COMET','MetricX'):
            base = d.xs(metric+'_gap', level='method')
            for norm in ('_z','_pct'):
                q = d.xs(metric+norm,level='method')
                np.testing.assert_allclose(base[['direction','local']],q[['direction','local']])

    def test_workloads_and_years(self):
        a = pd.read_csv('results/allocation.csv')
        np.testing.assert_allclose(a.slots,a.assigned)
        np.testing.assert_allclose(a.pooled-a.local,a.gain-a.loss,atol=1e-7)
        primary = a[a.period=='22-25'].set_index('method')
        self.assertTrue((primary.one_slots==48000).all())
        self.assertTrue((primary.slots==26677).all())
        self.assertEqual(primary.loc['MetricX_gap','single'],2183)
        self.assertEqual(primary.loc['COMET_sign','single'],1559)
        self.assertEqual(set(a[a.method.str.endswith('_history')].period),{'24','25','24-25'})
        late = a[(a.period=='24-25') & (a.method=='MetricX_gap')].iloc[0]
        self.assertAlmostEqual(late.pooled_diff, -69/1680*100)
        self.assertAlmostEqual(late.pooled_half,1.49803,places=4)

    def test_structural_eligibility(self):
        a = pd.read_csv('results/allocation.csv')
        for hits, both, budget in [('pooled','pooled_both','slots'),
                                   ('local','local_both','slots'),
                                   ('single','one_both','one_slots')]:
            self.assertTrue((a[hits]+a[both]<=a[budget]+1e-6).all())
        m = a[a.method=='MetricX_gap'].set_index('period')
        self.assertEqual(tuple(m.loc['24-25','slots']-m.loc['24-25',['local_both','pooled_both']]),
                         (1055,733))
        d = pd.read_csv('results/allocation_pairs.csv')
        es = d[(d.panel=='24_en-es') & (d.method=='MetricX_gap')]
        self.assertEqual(tuple(es[['pooled_slots','pooled_hits','pooled_both']].sum()),
                         (6617,1,6403))
        top = es.nlargest(2,'pooled_slots')
        self.assertEqual(top.pooled_both.sum(),3534)
        self.assertTrue((top.pooled_both==top.pooled_slots).all())

    def test_cost_and_paired_ratio(self):
        c = pd.read_csv('results/costs.csv').set_index('period').loc['24-25']
        self.assertAlmostEqual(c.indifference_ratio,1119/76)
        self.assertEqual(c.extra_items,-21062)
        b = np.arange(1.,25.)
        self.assertEqual(contrast(b,2*b),(50.,0.))

    def test_three_policy_loss(self):
        c = pd.read_csv('results/costs.csv').set_index('period').loc['24-25']
        self.assertAlmostEqual(c.mx_indifference_ratio,1057/77)
        self.assertEqual((c.order_wrong_diff,c.order_correct_diff),(1,-62))
        self.assertEqual(c.mx_extra_items-c.extra_items,1630)
        self.assertAlmostEqual(c.order_wrong_half,20.59192,places=4)
        self.assertAlmostEqual(c.order_correct_half,56.69520,places=4)
        x = pd.read_csv('results/allocation.csv').query("period=='24-25'").set_index('method')
        for rule, values in [('COMET_sign',(182,1680,450616)),('MetricX_gap',(106,561,471678)),
                             ('MetricX_sign',(183,1618,452246))]:
            self.assertEqual(tuple(x.loc[rule,['removed','delayed','pairs']]), values)
            self.assertEqual(x.loc[rule,'slots'],9689)

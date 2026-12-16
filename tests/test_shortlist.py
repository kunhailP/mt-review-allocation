"""Shortlist composition, matched sampling and reference totals."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from shortlist import pair_indices


class ShortlistTests(unittest.TestCase):
    def setUp(self):
        self.orig = pd.read_csv('results/shortlist.csv').set_index(['menu','period'])
        self.replay = pd.read_csv('results/shortlist_common.csv').set_index(['menu','period'])

    def test_pair_keys(self):
        self.assertEqual(pair_indices([[0,1,3],[1,2,3]]), [[0,1,2],[3,2,4]])
        a = pd.read_csv('results/shortlist_panels.csv').query("menu=='mqm'")
        self.assertEqual(a.shared_pairs.sum(),95)
        self.assertEqual(list(a[a.panel.str.startswith('24_')].shared_pairs),[6]*3)

    def test_ceiling_denominators(self):
        for m, counts in [('mqm',(4758,712,1343)), ('chrf',(5382,922,1517))]:
            r = self.orig.loc[m,'22-25']
            self.assertEqual((r.errors,r.disputes_found,r.local_ceiling),counts)
            self.assertAlmostEqual(r.beyond_local_pct,100*(r.errors-r.local_ceiling)/(r.errors-r.disputes_found))

    def test_archived_changes(self):
        for m, delta in [('mqm',-69/1680), ('chrf',122/2821)]:
            self.assertAlmostEqual(self.orig.loc[m,'24-25'].pool_diff,100*delta)
        for m, interval in [('mqm',(-10.02,-4.81)),('chrf',(5.09,8.45))]:
            s = self.orig.loc[m,'24']
            np.testing.assert_allclose(s.pool_diff+np.array([-1,1])*s.pool_half, interval, atol=.005)

    def test_primary_replay(self):
        a = self.orig.loc['mqm']
        b = self.replay.loc['mqm']
        for field in ['local','pool','slots','errors','pool_diff','pool_half']:
            np.testing.assert_allclose(a[field], b[field])

    def test_distinguish_streams(self):
        for m, error, direct, expected in [('mqm',890,94,164+1/3),('chrf',2028,788,449+1/3)]:
            r = self.replay.loc[m,'24']
            self.assertEqual((r.one_count,r.errors,r.direct),(12000,error,direct))
            self.assertAlmostEqual(r.direction,expected)
            self.assertAlmostEqual(r.direct_diff,100*(direct-expected)/error)
        self.assertEqual(self.orig.loc['chrf','24'].errors,1905)
        self.assertTrue((self.replay.xs('22-25',level=1).one_count==48000).all())

    def test_wmt24_tolerance(self):
        t = pd.read_csv('results/shortlist_wmt24_tolerance.csv')
        self.assertEqual(len(t), 4)
        self.assertTrue((t.one_count == 6000).all())
        for menu, expected in [('mqm', [863, 27]), ('chrf', [1679, 349])]:
            r = t[t.menu == menu].set_index('eps').loc[[.01, .02]]
            np.testing.assert_array_equal(r.errors, expected)
            agg = self.replay.loc[menu, '24']
            for key in ['errors', 'one_count', 'direction', 'direct']:
                self.assertAlmostEqual(r[key].sum(), agg[key])
            self.assertAlmostEqual(np.average(r.direct_diff, weights=r.errors), agg.direct_diff)
        loose = t[(t.menu == 'mqm') & (t.eps == .02)].iloc[0]
        self.assertEqual((loose.direction, loose.direct), (9, 10))
        np.testing.assert_allclose([loose.lower_mc, loose.upper_mc], [-16.89, 24.29], atol=.005)

    def test_wmt24_error_partition_after_ranking(self):
        d = pd.read_csv('results/shortlist_wmt24_strata.csv')
        for menu, expected in [('mqm', (641, 106, 20)), ('chrf', (641, 129, 127))]:
            part = d[d.menu == menu].set_index('subset')
            fields = ['errors','direction','direct']
            self.assertEqual(tuple(part.loc['shared', fields]), expected)
            np.testing.assert_allclose(part[fields].sum(), self.replay.loc[menu, '24'][fields])
            self.assertAlmostEqual(np.average(part.direct_diff, weights=part.errors),
                                   self.replay.loc[menu, '24'].direct_diff)
        batches = pd.read_csv('results/shortlist_batches.csv.gz')
        self.assertEqual(batches.query('year==24 and eps==0.02').shared_errors.sum(), 0)
        for field in ('errors','direction','direct'):
            self.assertTrue((batches['shared_'+field] <= batches[field]+1e-9).all())

    def test_paired_inclusion_across_shortlists(self):
        d = pd.read_csv('results/shortlist_shared.csv').set_index('year')
        np.testing.assert_allclose(d.direct_diff-d.direction_diff, d.contrast_diff)
        row = d.loc[24]
        self.assertAlmostEqual(row.direct_diff, 100*(127-20)/641)
        self.assertAlmostEqual(row.contrast_diff, 100*((127-129)-(20-106))/641)
        np.testing.assert_allclose(row.contrast_diff + np.array([-1,1])*row.contrast_half,
                                   [9.54,16.67], atol=.005)

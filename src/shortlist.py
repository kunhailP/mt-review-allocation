"""Compare the archived shortlists and replay both on shared WMT22–25 draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from allocation import METRICS, PERIODS, contrast, weights
from followup import draws

ROOT = Path('results')
MENUS = ('mqm', 'chrf')
BATCH = ROOT/'shortlist_batches.csv.gz'


def pair_indices(top):
    """Preserve primary RNG positions and append keys only for new chrF pairs."""
    pairs = [list(combinations(menu, 2)) for menu in top]
    keys = pairs[0] + sorted(set(pairs[1])-set(pairs[0]))
    return [[keys.index(pair) for pair in menu] for menu in pairs]


def replay(year):
    panels = []
    for i, path in enumerate(sorted(Path('data').glob(f'{year}_*.npz'))):
        with np.load(path) as d:
            a, c = d['values'], d['codes']
        top = [sorted(v.tolist()) for v in np.argsort(-a[:2].mean(1), kind='stable')[:, :6]]
        keys = pair_indices(top)
        rng = np.random.default_rng([712719, year, sum(map(ord, path.stem[3:])), 0])
        extra = np.random.default_rng([90217, year, i])
        panels.append((path.stem, a, c, top, keys, rng, extra))
    assert len(panels) == (2 if year == 25 else 3)
    rows = []
    for block in range(24):
        stack = [[], []]
        for panel, a, c, top, keys, rng, extra in panels:
            order = rng.permuted(np.broadcast_to(np.arange(len(c)), (250, len(c))), axis=1)
            count = len(set(keys[1])-set(keys[0]))
            coins = np.vstack([rng.choice([-1, 1], (15, 250)), extra.choice([-1, 1], (count, 250))])
            for m in range(2):
                stack[m].append(draws(a, c, top[m], order, coins[keys[m]]))
            for j, key in enumerate(keys[1]):
                if key < 15:
                    np.testing.assert_array_equal(stack[0][-1][:,:,key], stack[1][-1][:,:,j])
        for m, (menu, parts) in enumerate(zip(MENUS, stack)):
            data = np.stack(parts, axis=2)
            for eps in (.01, .02):
                ok = data[3] <= eps+1e-12
                err = ok & (data[0] > eps+1e-12)
                k = (ok & (data[5] > eps+1e-12)).sum(-1)
                first, local, one, pool = weights(data[METRICS['MetricX']], ok, k)
                quantities = dict(errors=err, slots=local, assigned=pool, local=local*err,
                                  pool=pool*err, one_count=one, direction=first*err,
                                  direct=one*err)
                for j, (panel, _, _, _, keys, _, _) in enumerate(panels):
                    # Select from the complete menu before scoring the intersection.
                    common = np.isin(keys[m], keys[1-m])
                    shared = {'shared_'+key: quantities[key][:,j,common].sum()
                              for key in ('errors','direction','direct')}
                    rows.append(dict(year=year, block=block, menu=menu, panel=panel, eps=eps, **shared,
                                     shared_pairs=len(set(keys[0]) & set(keys[1])),
                                     **{key: val[:,j].sum() for key, val in quantities.items()}))
    return pd.DataFrame(rows)


def archived():
    """Use the original independent menu-specific streams, excluding all replay rows."""
    keys = ['menu','year','block','eps']
    def read(name):
        d = pd.read_csv(ROOT/(name+'_batches.csv.gz'))
        d = d[(d.group=='WMT22-25') & (d.method=='MetricX_gap')].copy()
        d['year'] = (d.panel.str[:2] if 'panel' in d else d.year).astype(int)
        fields = ['approved','wrong','disputes','matched_hits','wrong_disputed','max_at_disputes']
        return d.groupby(keys)[fields].sum()
    l, p = read('followup'), read('transfer')
    pd.testing.assert_frame_equal(l.drop(columns=['max_at_disputes','matched_hits']),
                                  p.drop(columns=['max_at_disputes','matched_hits']))
    assert len(p) == 2*4*24*2
    return pd.DataFrame(dict(errors=l.wrong, slots=l.disputes, local=l.matched_hits,
                             pool=p.matched_hits, disputes_found=l.wrong_disputed,
                             local_ceiling=l.max_at_disputes, pooled_ceiling=p.max_at_disputes)).reset_index()


def table(df, common):
    fields = ['errors','slots','local','pool']
    fields += (['one_count','direction','direct'] if common else
               ['disputes_found','local_ceiling','pooled_ceiling'])
    rows = []
    for menu in MENUS:
        for period, years in PERIODS.items():
            d = df[(df.menu==menu) & df.year.isin(years)].groupby('block')[fields].sum()
            s = d.sum()
            row = dict(menu=menu, period=period, **s.to_dict())
            for left, right in [('local','pool')] + ([('direction','direct')] if common else []):
                delta, half = contrast(d[right]-d[left], d.errors)
                row[left+'_pct'] = 100*s[left]/s.errors
                row[right+'_pct'] = 100*s[right]/s.errors
                row[right+'_diff'], row[right+'_half'] = delta, half
            if common:
                np.testing.assert_allclose(s.one_count, 12000*len(years))
            else:
                row['beyond_local_pct'] = 100*(s.errors-s.local_ceiling)/(s.errors-s.disputes_found)
            rows.append(row)
    return pd.DataFrame(rows)


def wmt24_tolerance(d):
    """Direct minus direction-first recall at one review per WMT24 draw and tolerance."""
    rows = []
    for (menu, eps), subset in d[d.year == 24].groupby(['menu', 'eps']):
        counts = subset.groupby('block')[['errors', 'one_count', 'direction', 'direct']].sum()
        # Preserve zero-error blocks in the paired ratio calculation.
        change, half = contrast(counts.direct - counts.direction, counts.errors)
        rows.append(dict(menu=menu, eps=eps, **counts.sum().to_dict(),
                         direct_diff=change, lower_mc=change-half, upper_mc=change+half))
    return pd.DataFrame(rows)


def wmt24_strata(d):
    """Partition the WMT24 one-slot totals after ranking, keeping all 24 blocks."""
    fields = ['errors','direction','direct']
    rows = []
    for menu in MENUS:
        part = d[(d.year == 24) & (d.menu == menu)].groupby('block').sum(numeric_only=True)
        shared = part[['shared_'+k for k in fields]].set_axis(fields, axis=1)
        for subset, counts in [('shared', shared), ('exclusive', part[fields]-shared)]:
            change, half = contrast(counts.direct-counts.direction, counts.errors)
            rows.append(dict(menu=menu, subset=subset, **counts.sum().to_dict(),
                             direct_diff=change, lower_mc=change-half, upper_mc=change+half))
    return pd.DataFrame(rows)


def shared_inclusion(d):
    """Compare inclusion of identical errors across full menus, one slot per group."""
    fields = ['shared_errors', 'shared_direction', 'shared_direct']
    key = ['year','panel','block','eps']
    a, b = [d[d.menu == menu].set_index(key)[fields].sort_index() for menu in MENUS]
    pd.testing.assert_series_equal(a.shared_errors, b.shared_errors)
    rows = []
    for year in sorted(d.year.unique()):
        x, y = [part.loc[year].groupby('block').sum() for part in (a, b)]
        errors = x.shared_errors
        row = dict(year=year, errors=errors.sum())
        for menu, part in zip(MENUS, (x, y)):
            row[menu+'_direction'] = part.shared_direction.sum()
            row[menu+'_direct'] = part.shared_direct.sum()
        # Direct selection has the same capacity in both menus. The direction-first
        # comparator can itself change when the set of competitors changes.
        direct = y.shared_direct - x.shared_direct
        baseline = y.shared_direction - x.shared_direction
        for name, diff in [('direct', direct), ('direction', baseline),
                           ('contrast', direct - baseline)]:
            row[name+'_diff'], row[name+'_half'] = contrast(diff, errors)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize():
    d = pd.read_csv(BATCH)
    keys = ['year','block','eps']
    counts = ['errors','slots','assigned','local','pool','one_count','direction','direct']
    primary = d[d.menu=='mqm'].groupby(keys)[counts].sum()
    ref = pd.read_csv(ROOT/'allocation_batches.csv.gz')
    ref = ref[ref.method=='MetricX_gap'].rename(columns={'single':'direct','pooled':'pool',
                                                       'one_slots':'one_count'})
    pd.testing.assert_frame_equal(primary, ref.groupby(keys)[counts].sum(), check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-8)
    by_group = d.groupby(keys+['menu'])[counts].sum()
    np.testing.assert_allclose(by_group.assigned, by_group.slots)
    np.testing.assert_allclose(by_group.one_count, 250)
    by_panel = d.groupby(['menu','panel'])
    assert (by_panel.size()==48).all() and (by_panel.shared_pairs.nunique()==1).all()
    panels = by_panel[counts].sum().join(by_panel.shared_pairs.first()).reset_index()
    for name, result in [('shortlist',table(archived(),False)),
                         ('shortlist_shared',shared_inclusion(d)),
                         ('shortlist_wmt24_strata',wmt24_strata(d)),
                         ('shortlist_common',table(d,True)), ('shortlist_panels',panels),
                         ('shortlist_wmt24_tolerance',wmt24_tolerance(d))]:
        result.to_csv(ROOT/(name+'.csv'), index=False, float_format='%.12g')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--summarize',action='store_true')
    args = parser.parse_args()
    if not args.summarize:
        with ProcessPoolExecutor(max_workers=min(4,args.jobs)) as pool:
            blocks = list(pool.map(replay, range(22,26)))
        pd.concat(blocks,ignore_index=True).to_csv(BATCH,index=False,
                  compression={'method':'gzip','mtime':0})
    summarize()

"""Post-hoc allocation diagnostics. Replay the shared draws without storing item labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t, rankdata
from transfer import shared_batches
from small_queue import select

ROOT = Path('results')
METRICS = {'COMET': 8, 'MetricX': 9}
PERIODS = {'22': [22], '23': [23], '24': [24], '25': [25],
           '22-23': [22,23], '24-25': [24,25], '22-25': [22,23,24,25]}


def normalize(gaps):
    """Last axis contains the 15 signed differences for one direction."""
    ref = np.concatenate([gaps, -gaps], axis=-1)
    # Both signs make the reference mean exactly zero.
    sd = np.sqrt(np.square(ref).mean(axis=-1, keepdims=True))
    z = np.divide(gaps, sd, out=np.zeros_like(gaps), where=sd > 0)
    pct = (rankdata(ref, axis=-1, method='average')[..., :gaps.shape[-1]] - .5) / ref.shape[-1]
    return z, pct


def batches(year):
    files = sorted(Path('data').glob(f'{year}_*.npz'))
    assert len(files) == (2 if year == 25 else 3)
    for b, groups in shared_batches((files, 'mqm', str(year))):
        # variables x draws x directions x system pairs
        yield b, [f.stem for f in files], np.stack(groups, axis=2)


def train():
    """Simple historical logistic risks, fitted to earlier approvals only."""
    samples = []
    for year in (22,23):
        for _, _, a in batches(year):
            for eps in (.01,.02):
                ok = a[3] <= eps + 1e-12
                samples.append(np.column_stack([(a[3][ok]-eps), a[8][ok], a[9][ok],
                                                a[0][ok] > eps+1e-12]))
    d = np.concatenate(samples)
    rows = []
    for j, name in enumerate(METRICS, start=1):
        x, y = d[:, [0,j]], d[:, -1]
        mean, sd = x.mean(0), x.std(0)
        X = np.column_stack([np.ones(len(x)), (x-mean)/sd])
        beta = np.array([np.log(y.mean()/(1-y.mean())), 0., 0.])
        penalty = np.diag([0.,1.,1.])
        for _ in range(80):
            p = expit(X @ beta)
            h = (X.T * (p*(1-p))) @ X + penalty
            step = np.linalg.solve(h, X.T @ (p-y) + penalty @ beta)
            beta -= step
            if np.max(np.abs(step)) < 1e-9:
                break
        else:
            raise RuntimeError('Historical fit did not converge')
        slopes = beta[1:]/sd
        rows.append(dict(metric=name, train='22-23', approvals=len(y), errors=int(y.sum()),
                         intercept=beta[0]-slopes@mean, margin=slopes[0], gap=slopes[1]))
    return pd.DataFrame(rows)


def scores(a, eps, fit):
    yield 'random', np.zeros_like(a[3])
    yield 'human', a[3]
    yield 'COMET_bound', a[5]
    for metric, i in METRICS.items():
        x = a[i]
        yield metric+'_gap', x
        yield metric+'_sign', a[3]+(x>0)*(1+np.ptp(a[3], axis=(1,2), keepdims=True))
        z, pct = normalize(x)
        yield metric+'_z', z
        yield metric+'_pct', pct
        if fit:
            f = fit[metric]
            yield metric+'_history', f['intercept']+f['margin']*(a[3]-eps)+f['gap']*x


def weights(score, ok, k):
    """Uniform nonempty direction then top case, local K, pooled one and pooled K."""
    n, m, p = ok.shape
    nonempty = ok.any(-1)
    count = nonempty.sum(1)
    assert (count > 0).all()
    local_k = np.stack([nonempty, k], axis=-1).reshape(n*m,2)
    loc = select(score.reshape(n*m,p), ok.reshape(n*m,p), local_k).reshape(n,m,2,p)
    first = loc[:,:,0,:]/count[:,None,None]
    pooled_k = np.column_stack([np.ones(n, dtype=int), k.sum(1)])
    pooled = select(score.reshape(n,-1), ok.reshape(n,-1), pooled_k).reshape(n,2,m,p)
    return first, loc[:,:,1,:], pooled[:,0], pooled[:,1]


def replay(task):
    year, fit = task
    rows = []
    counts = {}
    for b, panels, a in batches(year):
        for e in (.01,.02):
            ok = a[3] <= e+1e-12
            wrong = ok & (a[0] > e+1e-12)
            defer = ok & (a[2] > e+1e-12)
            # This diagnostic uses truth only to characterize decisions after ranking.
            both = np.abs(a[0]) <= e+1e-12
            k = (ok & (a[5] > e+1e-12)).sum(-1)
            for name, score in scores(a, e, fit if year >= 24 else None):
                first, local, one, pool = weights(score, ok, k)
                if name in ('MetricX_gap','COMET_gap'):
                    # Aggregate within a fixed panel and unordered pair, retaining no individual ratings.
                    for j, panel in enumerate(panels):
                        key = (panel,name)
                        if key not in counts:
                            counts[key] = np.zeros((15,9))
                        counts[key] += np.column_stack([x[:,j].sum(0) for x in
                            (ok, wrong, pool, pool*wrong, one, one*wrong, pool*(score>0), pool*both, one*both)])
                def total(w):
                    return w.sum(axis=(0,2))
                fields = dict(errors=total(wrong), slots=k.sum(0), one_slots=total(one),
                              direction=total(first*wrong), single=total(one*wrong),
                              local=total(local*wrong), pooled=total(pool*wrong),
                              local_both=total(local*both), pooled_both=total(pool*both),
                              one_both=total(one*both), assigned=total(pool), removed=total(pool*wrong*defer),
                              delayed=total(pool*(~wrong)*defer), pairs=total(pool*a[1]),
                              gain=total(np.maximum(pool-local,0)*wrong),
                              loss=total(np.maximum(local-pool,0)*wrong))
                for j, panel in enumerate(panels):
                    rows.append(dict(year=year, block=b, panel=panel, eps=e, method=name,
                                     **{key: col[j] for key,col in fields.items()}))
    pairs = []
    for (panel,method), values in counts.items():
        for i, vals in enumerate(values):
            pairs.append([panel,method,i,*vals])
    cols = 'panel method pair approved errors pooled_slots pooled_hits one_slots one_hits pooled_positive pooled_both one_both'.split()
    return pd.DataFrame(rows), pd.DataFrame(pairs,columns=cols)


def contrast(diff, errors):
    """Paired ratio contrast and 95% MC half-width in percentage points."""
    assert len(errors) == 24 and errors.sum() > 0
    delta = diff.sum()/errors.sum()
    influence = (diff-delta*errors)/errors.mean()
    return 100*delta, 100*t.ppf(.975,23)*influence.std(ddof=1)/np.sqrt(24)


def summarize(df):
    orig = pd.read_csv(ROOT/'transfer_batches.csv.gz')
    orig = orig[(orig.menu=='mqm') & (orig.group=='WMT22-25')].copy()
    orig.year = orig.year.astype(int)
    ref = pd.read_csv(ROOT/'followup_batches.csv.gz')
    ref = ref[(ref.menu=='mqm') & (ref.group=='WMT22-25')].copy()
    ref['year'] = ref.panel.str[:2].astype(int)
    key = ['year','block','eps','method']
    local = ref.groupby(key).sum(numeric_only=True)
    pooled = orig.set_index(key)
    totals = df.groupby(key).sum(numeric_only=True)
    shared = totals.index.intersection(pooled.index)
    assert len(shared) == 7*4*24*2
    for f,g in [('pooled','matched_hits'),('single','retrieved'),('errors','wrong'),
                ('slots','disputes'),('assigned','disputes'),('one_slots','review'),
                ('removed','matched_wrong_deferred'),('delayed','matched_good_deferred'),
                ('pairs','matched_extra_pairs')]:
        np.testing.assert_allclose(totals.loc[shared,f], pooled.loc[shared,g], atol=1e-7)
    np.testing.assert_allclose(totals.loc[shared,'local'], local.loc[shared,'matched_hits'],atol=1e-7)
    rows, ceilings, costs = [], [], []
    for period, years in PERIODS.items():
        d = df[df.year.isin(years)]
        r = orig[orig.year.isin(years) & (orig.method=='COMET_bound')].sum(numeric_only=True)
        lim = ref[ref.year.isin(years) & (ref.method=='COMET_bound')].max_at_disputes.sum()
        ceilings.append(dict(period=period, errors=r.wrong, hits=r.wrong_disputed,
                             local=lim, pooled=r.max_at_disputes, rerank=lim-r.wrong_disputed,
                             reallocate=r.max_at_disputes-lim, residual=r.wrong-r.max_at_disputes,
                             no_slots=r.no_dispute_errors, singleton_ceiling=r.possible_one))
        for name, data in d.groupby('method'):
            if data.year.nunique() != len(years):
                continue
            w = data.groupby('block').sum(numeric_only=True).drop(columns=['year','eps'])
            ss = w.sum()
            assert np.isclose(ss.one_slots, 12000*len(years))
            assert ss.errors == r.wrong
            row = dict(period=period,method=name,**ss.to_dict())
            for dest, base in [('single','direction'),('pooled','local')]:
                for col in [dest,base]:
                    row[col+'_pct'] = 100*ss[col]/ss.errors
                row[dest+'_diff'],row[dest+'_half'] = contrast(w[dest]-w[base],w.errors)
            rows.append(row)
        x = d.groupby('method').sum(numeric_only=True)
        diff = x.loc['COMET_sign']-x.loc['MetricX_gap']
        mx = x.loc['MetricX_sign']-x.loc['MetricX_gap']
        order = d[d.method.isin(['MetricX_sign','COMET_sign'])].groupby(
            ['method','block'])[['removed','delayed']].sum()
        paired = order.loc['MetricX_sign']-order.loc['COMET_sign']
        assert len(paired) == 24
        half = t.ppf(.975,23)*paired.std(ddof=1)*np.sqrt(24)
        costs.append(dict(period=period, extra_wrong_deferred=diff.removed,
                          extra_correct_deferred=diff.delayed, extra_items=diff.pairs,
                          indifference_ratio=diff.delayed/diff.removed if diff.removed else np.nan,
                          mx_extra_wrong_deferred=mx.removed, mx_extra_correct_deferred=mx.delayed,
                          mx_extra_items=mx.pairs,
                          mx_indifference_ratio=mx.delayed/mx.removed if mx.removed else np.nan,
                          order_wrong_diff=paired.removed.sum(), order_wrong_half=half.removed,
                          order_correct_diff=paired.delayed.sum(), order_correct_half=half.delayed))
    for file, data in [('allocation',rows),('ceilings',ceilings),('costs',costs)]:
        pd.DataFrame(data).to_csv(ROOT/(file+'.csv'),index=False,float_format='%.12g')
    panel = df.groupby(['panel','method']).sum(numeric_only=True).drop(columns=['year','eps','block'])
    panel.to_csv(ROOT/'allocation_panels.csv',float_format='%.12g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    output = ROOT/'allocation_batches.csv.gz'
    if not args.summarize:
        fit = train()
        fit.to_csv(ROOT/'historical_fit.csv',index=False)
        params = fit.set_index('metric').to_dict('index')
        with ProcessPoolExecutor(args.jobs) as pool:
            blocks = list(pool.map(replay, [(y,params) for y in range(22,26)]))
        details, pairs = zip(*blocks)
        pd.concat(pairs).to_csv(ROOT/'allocation_pairs.csv',index=False,float_format='%.12g')
        pd.concat(details).to_csv(output,index=False,compression={'method':'gzip','mtime':0})
    summarize(pd.read_csv(output))

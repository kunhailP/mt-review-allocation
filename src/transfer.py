"""Reallocate the exact same slots among distinct translation directions within a year."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from followup import draws,assess

def shared_batches(task):
    """Generate exactly the same shared source permutations for both analyses."""
    files,menu,year=task
    states=[]
    for f in files:
        tag,lp=f.stem.split('_',1)
        number={'20.mqm':2000,'21.news':2101,'21.tedtalks':2102}.get(tag,tag)
        rng=np.random.default_rng([712719,int(number),sum(map(ord,lp)),int(menu=='chrf')])
        with np.load(f) as d:
            a,c=d['values'],d['codes']
        top=sorted(np.argsort(-a[int(menu=='chrf')].mean(0),kind='stable')[:6].tolist())
        states.append((rng,a,c,top))
    for b in range(24):
        stack=[]
        for rng,a,c,top in states:
            order=rng.permuted(np.broadcast_to(np.arange(len(c)),(250,len(c))),axis=1)
            stack.append(draws(a,c,top,order,rng.choice([-1,1],(15,250))))
        yield b, stack


def run(task):
    files,menu,year=task
    group='WMT'+year[:2] if year.startswith(('20','21')) else 'WMT22-25'
    names=['chrF','COMET','MetricX'][:2 if year.startswith(('20','21.')) else 3]
    rec=[]
    for b, stack in shared_batches(task):
        merged=np.concatenate(stack,axis=-1)
        for ep in [.01,.02]:
            for item in assess(merged,ep,names):
                rec.append(dict(group=group,menu=menu,year=year,block=b,eps=ep,**item))
    return pd.DataFrame(rec)

def summarize(merged,source):
    source['year']=source.panel.str.split('_').str[0]
    rows=[]
    for selection,d,f in [('all',merged,source),('without_ru',merged[merged.year.str.startswith('21.')],
                            source[source.year.str.startswith('21.')&~source.panel.str.endswith('ru')])]:
        if selection=='all': d=d[~d.year.str.endswith('-noRU')]
        else: d=d[d.year.str.endswith('-noRU')]
        for (group,menu,method),w in d.groupby(['group','menu','method']):
            other=f[(f.group==group)&(f.menu==menu)&(f.method==method)]
            pool=w.groupby('block').sum(numeric_only=True)
            local=other.groupby('block').sum(numeric_only=True)
            for col in ['approved','wrong','disputes','wrong_disputed']:
                assert np.allclose(pool[col],local[col]),col
            assert (pool.max_at_disputes>=local.max_at_disputes).all()
            r=dict(selection=selection,group=group,menu=menu,method=method)
            P=pool.sum()
            L=local.sum()
            r.update(errors=P.wrong,capacity=P.disputes,disputed_errors=P.wrong_disputed,
                     local_max=L.max_at_disputes,pool_max=P.max_at_disputes,
                     local_hits=L.matched_hits,pool_hits=P.matched_hits)
            for tag,s in [('local',L),('pool',P)]:
                for col in ['wrong_deferred','good_deferred','extra_pairs']:
                    r[tag+'_'+col]=s['matched_'+col]
            for tag,diff in [('move',pool.matched_hits-local.matched_hits),('total',pool.matched_hits-local.wrong_disputed)]:
                delta=diff.sum()/P.wrong
                vals=(diff-delta*pool.wrong)/pool.wrong.mean()
                r[tag]=delta
                r[tag+'_half']=t.ppf(.975,23)*vals.std()/np.sqrt(24)
            ref=f[(f.group==group)&(f.menu==menu)&(f.method=='COMET_bound')].groupby('block').sum(numeric_only=True)
            for tag,arm in [('local',local),('pool',pool)]:
                for col in ['matched_wrong_deferred','matched_good_deferred']:
                    delta=arm[col]-ref[col]
                    # MC error on expected difference per 6,000 draws, in count units.
                    r[tag+'_'+col+'_diff_half']=t.ppf(.975,23)*delta.std()*np.sqrt(24)
            rows.append(r)
    return pd.DataFrame(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    path='results/transfer_batches.csv.gz'
    if not args.summarize:
        tasks=[]
        for year in ['20.mqm','21.news','21.tedtalks','22','23','24','25']:
            group=sorted(Path('data').glob(year+'_*.npz'))
            assert len(group) in [2,3]
            tasks.append((group,'mqm',year))
            if year.startswith('21.'):
                tasks.append(([f for f in group if 'en-ru' not in f.stem],'mqm',year+'-noRU'))
            if len(year)==2:
                tasks.append((group,'chrf',year))
        with ProcessPoolExecutor(args.jobs) as pool:
            d=pd.concat(pool.map(run,tasks),ignore_index=True)
        d.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    z=summarize(pd.read_csv(path),pd.read_csv('results/followup_batches.csv.gz'))
    z.to_csv('results/transfer.csv',index=False,float_format='%.10g')
    print(z.query('method in ["COMET_sign","human","MetricX_sign"]').round(4).to_string(index=False))

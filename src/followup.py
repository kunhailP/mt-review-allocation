"""Post-hoc, correlated 15-pair evaluation and a second human look. No adaptive error claim."""
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t
from joint import estimates
from small_queue import select
from audit import Z

def human_upper(y,p,k,N,sign,budget):
    """Original pilot contribution and all distinct post-pilot values through budget."""
    ix=p[:,:50+budget]
    keep=np.arange(ix.shape[1])
    py=(y[ix]*(keep<k[:,None])).sum(1)
    R=len(y)-k
    n=R.clip(max=budget)
    post=(keep>=k[:,None])&(keep<(k+n)[:,None])
    mu=(y[ix]*post).sum(1)/n.clip(1)
    ss=(((y[ix]-mu[:,None])*post)**2).sum(1)
    se=np.sqrt(ss*R*(R-n)/n.clip(1)/(n-1).clip(1))/N
    return sign*(py+R*mu)/N+Z*se

def draws(a,c,top,order,coins):
    B,N=order.shape
    nmetrics=a.shape[0]-1
    pairs=[]
    for no,(i,j) in enumerate(itertools.combinations(top,2)):
        different=c[:,i]!=c[:,j]
        v=(a[:,:,j]-a[:,:,i])[:,different]
        kept=different[order]
        k=kept[:,:50].sum(1)
        ix=np.cumsum(different)-1
        p=ix[order[kept]].reshape(B,-1)
        py,e,s=estimates(v,k,p,N)
        sign=np.where(abs(py)<1e-12,coins[no],-np.sign(py))
        upper=sign*e+Z*s
        second=human_upper(v[0],p,k,N,sign,100)
        y=sign*(v[0].sum()/N)
        cost=(v.shape[1]-k-50).clip(0,50)
        gap=sign*v[1:].sum(1)[:,None]/N
        pairs.append(np.vstack([y,cost,second,upper,gap,sign*e[0],s[0],-abs(py)]))
    return np.stack(pairs,axis=-1)

def assess(data,eps,names):
    truth,cost,second,incumbent=data[:4]
    accepted=incumbent<=eps+1e-12
    errors=accepted&(truth>eps+1e-12)
    lose=accepted&(second>eps+1e-12)
    ks=accepted.any(1)[:,None].astype(int)
    scores={'random':np.zeros_like(incumbent),'human':incumbent,'point':data[-3],'standardized':(incumbent-eps)/np.maximum(data[-2],1e-12),'pilot':data[-1]}
    for j,m in enumerate(names):
        scores[m+'_bound']=data[4+j]
        scores[m+'_gap']=data[4+len(names)+j]
        # Lexicographic priority: positive metric objection, then incumbent limit.
        scores[m+'_sign']=incumbent+(scores[m+'_gap']>0)*(1+np.ptp(incumbent,axis=1,keepdims=True))
    disputed=accepted&(data[4+names.index('COMET')]>eps+1e-12)
    blocked=~disputed.any(1)
    capacity=disputed.sum(1)
    limits=np.column_stack([ks,capacity])
    for name,score in scores.items():
        weights,matched=select(score,accepted,limits).transpose(1,0,2)
        if name=='COMET_bound':
            assert np.allclose(matched,disputed)
        yield dict(method=name,approved=accepted.sum(),wrong=errors.sum(),review=ks.sum(),
                   retrieved=(weights*errors).sum(),matched_hits=(matched*errors).sum(),
                   matched_wrong_deferred=(matched*(errors&lose)).sum(),
                   matched_good_deferred=(matched*(lose&~errors)).sum(),
                   matched_extra_pairs=(matched*cost).sum(),
                   disputes=disputed.sum(),wrong_disputed=(disputed&errors).sum(),empty=blocked.sum(),
                   possible_one=errors.any(1).sum(),all_queues=len(ks),removed_wrong=(weights*(errors&lose)).sum(),
                   removed_good=(weights*(lose&~errors)).sum(),extra_pairs=(weights*cost).sum(),
                   no_dispute_errors=errors[blocked].sum(),max_at_disputes=np.minimum(errors.sum(1),disputed.sum(1)).sum())

def run(task):
    f,menu=task
    year,lp=f.stem.split('_',1)
    number={'20.mqm':2000,'21.news':2101,'21.tedtalks':2102}.get(year,year)
    group='WMT'+year[:2] if year.startswith(('20','21')) else 'WMT22-25'
    rng=np.random.default_rng([712719,int(number),sum(map(ord,lp)),int(menu=='chrf')])
    with np.load(f) as d:
        a=d['values']
        c=d['codes']
    names=['chrF','COMET','MetricX'][:len(a)-1]
    N=len(c)
    top=sorted(np.argsort(-a[int(menu=='chrf')].mean(0),kind='stable')[:6].tolist())
    records=[]
    for b in range(24):
        order=rng.permuted(np.broadcast_to(np.arange(N),(250,N)),axis=1)
        coins=rng.choice([-1,1],(15,250))
        data=draws(a,c,top,order,coins)
        for eps in [.01,.02]:
            for row in assess(data,eps,names):
                records.append(dict(group=group,panel=f.stem,menu=menu,block=b,eps=eps,**row))
    return pd.DataFrame(records)

def summarize(df):
    rows=[]
    for key,w in df.groupby(['group','menu']):
        totals=w.groupby(['method','block']).sum(numeric_only=True)
        human=totals.loc['human']
        for method,b in totals.groupby(level=0):
            b=b.droplevel(0)
            s=b.sum()
            row=dict(group=key[0],menu=key[1],method=method)
            row.update(s.drop('eps').to_dict())
            if s.wrong==0:
                rows.append(dict(**row,recall=np.nan,precision=0.,removal_rate=np.nan,pairs_per_review=s.extra_pairs/s.review))
                continue
            for col in ['retrieved','removed_wrong','matched_hits']:
                bdiff=b[col]-human[col]
                delta=bdiff.sum()/s.wrong
                residual=(bdiff-delta*b.wrong)/b.wrong.mean()
                row[col+'_delta']=delta
                row[col+'_half']=t.ppf(.975,23)*residual.std()/np.sqrt(24)
            row.update(matched_recall=s.matched_hits/s.wrong,bound=s.max_at_disputes/s.wrong,recall=s.retrieved/s.wrong,precision=s.retrieved/s.review,
                     removal_rate=s.removed_wrong/s.wrong,pairs_per_review=s.extra_pairs/s.review,
                     good_per_wrong=s.removed_good/s.removed_wrong if s.removed_wrong else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    path='results/followup_batches.csv.gz'
    if not args.summarize:
        main=sorted(Path('data').glob('??_*.npz'))
        extra=sorted(Path('data').glob('2[01].*_*.npz'))
        tasks=[(f,'mqm') for f in main+extra]+[(f,'chrf') for f in main]
        with ProcessPoolExecutor(args.jobs) as pool:
            pd.concat(pool.map(run,tasks),ignore_index=True).to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    d=pd.read_csv(path)
    out=summarize(d)
    bypanel=summarize(d.assign(group=d.panel))
    bypanel.to_csv('results/followup_panels.csv',index=False,float_format='%.10g')
    windows=d[d.group=='WMT22-25'].copy()
    windows['group']=np.where(windows.panel.str[:2].isin(['22','23']),'WMT22-23','WMT24-25')
    summarize(windows).to_csv('results/followup_windows.csv',index=False,float_format='%.10g')
    out.to_csv('results/followup.csv',index=False,float_format='%.10g')
    print(out.query('menu=="mqm"')[['group','method','wrong','retrieved','recall','removed_wrong','removed_good','good_per_wrong','pairs_per_review']].round(4).to_string(index=False))

"""Equal-workload error retrieval. Each queue fixes panel, tolerance and simulation batch."""
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t
from audit import sample,Z
from joint import estimates

LABELS=['second','original','standardized','raw_metric','pilot','second_z']
BUDGETS=['disagree','1%','5%','10%']

def rank_hits(score,wrong,ks):
    """Expected wrong cases retrieved, uniform fractional allocation across a tied cutoff."""
    if len(score)==0: return np.zeros(len(ks))
    assert np.isfinite(score).all()
    order=np.argsort(-score,kind='stable')
    neg=-score[order]
    cum=np.append(0,np.cumsum(wrong[order]))
    k=np.asarray(ks,dtype=int)
    assert ((k>=0)&(k<=len(score))).all()
    cut=neg[np.maximum(k-1,0)]
    lo=np.searchsorted(neg,cut,'left')
    hi=np.searchsorted(neg,cut,'right')
    return cum[lo]+(cum[hi]-cum[lo])*(k-lo)/(hi-lo)

def queue(rows,eps,original):
    sign,truth,py,metric,eh,em,sh,sm=rows
    e,s=np.stack([eh,em]),np.stack([sh,sm])
    slack=sign*e+Z*s-eps
    passed=slack<=1e-12
    mask=passed[original]
    fail=mask&~passed[1-original]
    wrong=sign*truth>eps+1e-12
    n=mask.sum()
    ks=np.array([fail.sum(),*[int(np.floor(n*q+.5)) for q in [.01,.05,.1]]])
    z=slack/np.maximum(s,1e-12)
    policy=[slack[1-original],slack[original],z[original],sign*metric,-abs(py),z[1-original]]
    counts=np.stack([rank_hits(x[mask],wrong[mask],ks) for x in policy],axis=1)
    assert np.isclose(counts[0,0],(fail&wrong).sum())
    return n,wrong[mask].sum(),ks,counts

def panel_job(job):
    f,menu,metric=job
    year,lp=f.stem.split('_',1)
    number={'20.mqm':2000,'21.news':2101,'21.tedtalks':2102}.get(year,year)
    group='WMT'+year[:2] if year.startswith(('20','21')) else 'WMT22-25'
    with np.load(f) as d:
        a=d['values']
        c=d['codes']
    top=sorted(np.argsort(-a[int(menu=='chrf')].mean(0),kind='stable')[:6].tolist())
    N=len(c)
    sets=[]
    for i,j in itertools.combinations(top,2):
        ix=c[:,i]!=c[:,j]
        v=(a[[0,2 if metric=='COMET' else 3],:,j]-a[[0,2 if metric=='COMET' else 3],:,i])[:,ix]
        sets.append((v,np.random.default_rng([16122026,int(number),sum(map(ord,lp)),i,j,1 if menu=='mqm' else 2])))
    out=[]
    for b in range(24):
        data=[]
        for v,rng in sets:
            k,p,fair=sample(v,N,250,50,rng)
            py,e,s=estimates(v,k,p,N)
            sign=np.where(abs(py)<1e-12,fair,-np.sign(py))
            truth=np.full(250,v[0].sum()/N)
            mean_metric=np.full(250,v[1].sum()/N)
            data.append(np.stack([sign,truth,py,mean_metric,*e,*s]))
        data=np.concatenate(data,axis=1)
        for ep in [.01,.02]:
            for idx,direction in enumerate(['H_to_M','M_to_H']):
                n,w,ks,hits=queue(data,ep,idx)
                for budget,k,counts in zip(BUDGETS,ks,hits):
                    out.append(dict(group=group,panel=f.stem,N=N,menu=menu,metric=metric,block=b,eps=ep,
                        direction=direction,budget=budget,trials=data.shape[1],approved=n,wrong=w,review=k,
                        **dict(zip(LABELS,counts))))
    return pd.DataFrame(out)

def summarize(df,by,labels=LABELS):
    """Pooled ratios with paired batch influence intervals; fixed panels, no task resampling."""
    cols=['trials','approved','wrong','review']+labels
    parts=[]
    for key,d in df.groupby(by):
        b=d.groupby('block')[cols].sum()
        total=b.sum()
        row=dict(zip(by,key))
        row.update(total.to_dict())
        row['workload']=total.review/total.approved
        row['error_rate']=total.wrong/total.approved
        for label in labels:
            row['precision_'+label]=total[label]/total.review if total.review else np.nan
            row['recall_'+label]=total[label]/total.wrong if total.wrong else np.nan
            if total.wrong:
                delta=(total[label]-total.original)/total.wrong
                influence=(b[label]-b.original-delta*b.wrong)/b.wrong.mean()
                row['delta_'+label]=delta
                row['half_'+label]=t.ppf(.975,len(b)-1)*influence.std()/np.sqrt(len(b))
        parts.append(row)
    return pd.DataFrame(parts)

def run(workers):
    main=sorted(Path('data').glob('??_*.npz'))
    extra=sorted(Path('data').glob('2[01].*_*.npz'))
    assert len(main)==11 and len(extra)==8
    jobs=[(f,'mqm','COMET') for f in main+extra]+[(f,'mqm','MetricX') for f in main]+[(f,'chrf','COMET') for f in main]
    with ProcessPoolExecutor(workers) as pool:
        allrows=pd.concat(pool.map(panel_job,jobs),ignore_index=True)
    allrows.to_csv('results/recheck_batches.csv.gz',index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--summarize',action='store_true')
    a=ap.parse_args()
    if not a.summarize: run(a.jobs)
    d=pd.read_csv('results/recheck_batches.csv.gz')
    key=['group','menu','metric','direction','budget']
    for name,cols in [('recheck',key),('review_panels',key+['panel']),('review_tolerance',key+['eps'])]:
        summarize(d,cols).to_csv('results/'+name+'.csv',index=False,float_format='%.10g')

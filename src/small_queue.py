"""Alternative queues: one draw per system pair. Post-hoc operational sensitivity."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import itertools
import numpy as np
import pandas as pd
from audit import sample,Z
from joint import estimates
from recheck import summarize,LABELS

POLICIES=LABELS+['point','reversed','mixture']

def select(score,active,ks):
    """Inclusion probabilities at fixed integer budgets for each row, ties split evenly."""
    score=np.where(active,score,-np.inf)
    sorted_scores=np.sort(score,axis=1)[:,::-1]
    ix=np.maximum(ks-1,0)
    cut=np.take_along_axis(sorted_scores,ix,axis=1)
    above=(score[:,None,:]>cut[:,:,None])&active[:,None,:]
    tied=(score[:,None,:]==cut[:,:,None])&active[:,None,:]
    frac=(ks-above.sum(2))/tied.sum(2).clip(1)
    prob=above+tied*frac[:,:,None]
    assert np.allclose(prob.sum(2),ks)
    return prob

def lookup(rows,eps,idx):
    sign,truth,py,metric,eh,em,sh,sm=rows
    e,s=np.stack([eh,em]),np.stack([sh,sm])
    upper=sign*e+Z*s-eps
    accepted=upper<=1e-12
    mask=accepted[idx]
    wrong=mask&(sign*truth>eps+1e-12)
    revoked=mask&~accepted[1-idx]
    n=mask.sum(1)
    ks=np.column_stack([revoked.sum(1),n>0]).astype(int)
    z=upper/np.maximum(s,1e-12)
    scores=[upper[1-idx],upper[idx],z[idx],sign*metric,-abs(py),z[1-idx],sign*e[idx],-sign*metric]
    hits=np.stack([(select(x,mask,ks)*wrong[:,None,:]).sum((0,2)) for x in scores],axis=1)
    hits=np.column_stack([hits,(hits[:,1]+hits[:,3])/2])
    assert np.isclose(hits[0,0],(wrong&revoked).sum())
    return mask.sum(),wrong.sum(),ks.sum(0),hits,(wrong&(sign*metric<=0)).sum()

def job(task):
    f,metric=task
    year,lp=f.stem.split('_',1)
    number={'20.mqm':2000,'21.news':2101,'21.tedtalks':2102}.get(year,year)
    group='WMT'+year[:2] if year.startswith(('20','21')) else 'WMT22-25'
    with np.load(f) as d:
        a=d['values']
        c=d['codes']
    top=sorted(np.argsort(-a[0].mean(0),kind='stable')[:6].tolist())
    N=len(c)
    sets=[]
    for i,j in itertools.combinations(top,2):
        ix=c[:,i]!=c[:,j]
        v=(a[[0,{'chrF':1,'COMET':2,'MetricX':3}[metric]],:,j]-a[[0,{'chrF':1,'COMET':2,'MetricX':3}[metric]],:,i])[:,ix]
        sets.append((v,np.random.default_rng([16122026,int(number),sum(map(ord,lp)),i,j,1])))
    out=[]
    for b in range(24):
        data=[]
        for v,rng in sets:
            k,p,fair=sample(v,N,250,50,rng)
            py,e,s=estimates(v,k,p,N)
            sign=np.where(abs(py)<1e-12,fair,-np.sign(py))
            data.append(np.stack([sign,np.full(250,v[0].sum()/N),py,np.full(250,v[1].sum()/N),*e,*s]))
        data=np.stack(data,axis=2)
        for ep in [.01,.02]:
            for idx,direction in enumerate(['H_to_M','M_to_H']):
                n,w,ks,hits,miss=lookup(data,ep,idx)
                for budget,k,counts in zip(['disagree','one'],ks,hits):
                    out.append(dict(group=group,panel=f.stem,N=N,metric=metric,block=b,eps=ep,direction=direction,
                        budget=budget,trials=3750,approved=n,wrong=w,review=k,aligned_error=miss,**dict(zip(POLICIES,counts))))
    return pd.DataFrame(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    path='results/queues_batches.csv.gz'
    if not args.summarize:
        main=sorted(Path('data').glob('??_*.npz'))
        extra=sorted(Path('data').glob('2[01].*_*.npz'))
        tasks=[(f,m) for f in main+extra for m in ['chrF','COMET']]+[(f,'MetricX') for f in main]
        with ProcessPoolExecutor(args.jobs) as pool:
            pd.concat(pool.map(job,tasks),ignore_index=True).to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    d=pd.read_csv(path)
    keys=['group','metric','direction','budget']
    for name,by in [('queues',keys),('queue_panels',keys+['panel'])]:
        summary=summarize(d,by,POLICIES)
        summary['aligned_error']=d.groupby(by).aligned_error.sum().values
        summary.to_csv('results/'+name+'.csv',index=False,float_format='%.10g')

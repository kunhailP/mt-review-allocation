"""Exploratory pilot-only prediction of whether a correct certificate will switch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from audit import panels,sample,Z
from joint import older,estimates,forecast

def score(d,x,keep,N,eps):
    # Only the distinct pilot values, their mask and size of the remaining frame are used.
    k=keep.sum(1)
    R=d.shape[1]-k
    n=np.minimum(R,50)
    def center(z):
        return (z-(z*keep).sum(1,keepdims=True)/k[:,None].clip(1))*keep
    a,b=center(d),center(x)
    yy=(a*a).sum(1)
    xx=(b*b).sum(1)
    r=np.divide((a*b).sum(1),np.sqrt(xx*yy),out=np.zeros(len(k)),
                where=(xx>1e-12)&(yy>1e-12)).clip(0,1)
    distance=eps+abs((d*keep).sum(1))/50.
    sd=np.sqrt(R*(R-n)/n.clip(1)*yy/(k-1).clip(1))/N
    h=np.divide(distance,sd,out=np.full_like(distance,-1.),where=sd>1e-12)
    net,gross,_=forecast(h,r)
    return np.stack([r,gross,net])

def one(task):
    f,menu,i,j=task
    year,lp=f.stem.split('_',1)
    number={'21.news':2101,'21.tedtalks':2102}.get(year,year)
    rng=np.random.default_rng([16122026,int(number),sum(map(ord,lp)),i,j,1])
    with np.load(f) as data:
        mask=data['codes'][:,i]!=data['codes'][:,j]
        v=(data['values'][[0,2],:,j]-data['values'][[0,2],:,i])[:,mask]
    N=len(mask)
    truth=v[0].sum()/N
    rows=[]
    for block in range(24):
        k,p,fair=sample(v,N,250,50,rng)
        py,e,s=estimates(v,k,p,N)
        sign=np.where(abs(py)<1e-12,fair,-np.sign(py))
        for eps in [.01,.02]:
            valid=sign*truth<=eps+1e-12
            correct=valid&(sign*e+Z*s<=eps+1e-12)
            change=correct[1].astype(int)-correct[0].astype(int)
            keep=np.arange(len(v[0]))<k[:,None]
            # Mask all post-pilot values before invoking the predictor.
            q=score(np.where(keep,v[0,p],0.),np.where(keep,v[1,p],0.),keep,N,eps)
            rows.append(np.vstack([q,change]).T)
    return f.stem,np.stack(rows).reshape(24,2,250,4)

def auc(scores,labels):
    n=labels.sum()
    return (rankdata(scores)[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n))

def report(records):
    out=[]
    for early,group in [(False,'primary'),(True,'replication')]:
        sel=np.array([v for name,v in records if name.startswith('21.')==early])
        for ix,part in [(0,'all'),(1,'0.01'),(2,'0.02')]:
            d=sel if ix==0 else sel[:,:,ix-1]
            r,g,b,c=d.reshape(-1,4).T
            y=c!=0
            for name,x in [('r',r),('gross',g),('net',b)]:
                cut=np.quantile(x,.90)
                hi=x>=cut
                out.append(dict(group=group,eps=part,score=name,auc=auc(x,y),n=len(y),
                          rate=y.mean(),net=c.mean(),mean_prediction=x.mean(),cut=cut,
                          share=hi.mean(),top_rate=y[hi].mean(),top_net=c[hi].mean(),rest_rate=y[~hi].mean()))
    a=pd.DataFrame(out)
    a.to_csv('results/pilot.csv',index=False,float_format='%.10g')
    print(a[a.eps=='all'].round(6).to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        report(list(pool.map(one,[x for x in panels() if x[1]=='mqm']+list(older()))))

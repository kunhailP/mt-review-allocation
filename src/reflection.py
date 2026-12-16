"""Post-hoc equal-variance contrasts. Full-population parameters only for this diagnostic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from audit import panels,sample,Z
from joint import older

T=np.array([0,.5,1.,1.5,2.])[:,None]

def reflect(v,N,k,p,fair):
    M=v.shape[1]
    y,x=v
    R=M-k
    n=R.clip(max=50)
    ix=p[:,:100]
    m=np.arange(ix.shape[1])
    pil=m<k[:,None]
    post=(~pil)&(m<(k+n)[:,None])
    py=(y[ix]*pil).sum(1)
    direction=np.where(abs(py)<1e-12,fair,-np.sign(py))
    truth=y.sum()/N
    human=(py+R*(y[ix]*post).sum(1)/n.clip(1))/N
    w=np.stack([y,x,y*y,x*x,x*y])
    sy,sx,yy,xx,xy=w.sum(1)[:,None]-(w[:,ix]*pil).sum(2)
    corr=(sx-R*(x[ix]*post).sum(1)/n.clip(1))/N
    vx=(xx-sx*sx/R.clip(1)).clip(0)
    vy=(yy-sy*sy/R.clip(1)).clip(0)
    c=xy-sx*sy/R.clip(1)
    beta=np.divide(c,vx,out=np.zeros_like(c),where=(vx>1e-12)&(vy>1e-12)).clip(0)
    lam=T*beta
    est=human+lam*corr
    sd=np.sqrt((vy-2*lam*c+lam*lam*vx).clip(0)*R*(R-n)/n.clip(1)/(R-1).clip(1))/N
    assert np.allclose(sd,sd[::-1],atol=1e-11)
    return direction,truth,est,sd

def one(task):
    f,menu,i,j=task
    year,lp=f.stem.split('_',1)
    number={'21.news':2101,'21.tedtalks':2102}.get(year,year)
    rng=np.random.default_rng([372057,int(number),sum(map(ord,lp)),i,j,1])
    with np.load(f) as d:
        mask=d['codes'][:,i]!=d['codes'][:,j]
        v=(d['values'][[0,2],:,j]-d['values'][[0,2],:,i])[:,mask]
    rows=[]
    for b in range(24):
        sign,truth,est,sd=reflect(v,len(mask),*sample(v,len(mask),250,50,rng))
        upper=sign*est+Z*sd
        stress=np.sign(truth)*est+Z*sd<abs(truth)-1e-12
        for eps in [.01,.02]:
            valid=sign*truth<=eps+1e-12
            ok=valid&(upper<=eps+1e-12)
            bad=~valid&(upper<=eps+1e-12)
            rows.extend((f.stem,i,j,b,eps,t,good.sum(),err.sum(),(good!=ok[0]).sum(),st.sum())
                      for t,good,err,st in zip(T[:,0],ok,bad,stress))
    return rows

def report(df):
    df['group']=np.where(df.panel.str.startswith('21.'),'replication','primary')
    d=df.groupby(['group','block','t'])[['correct','wrong','gross','stress']].mean()/250
    d['net']=d.correct-d.groupby(level=[0,1]).correct.transform('first')
    d['paired']=d.correct-d.correct.unstack('t').iloc[:,::-1].to_numpy().ravel()
    a=d.groupby(level=[0,2])
    from scipy.stats import t
    u=a.mean().join((a.std()*t.ppf(.975,23)/np.sqrt(24)).add_suffix('_half'))
    u.to_csv('results/reflection.csv',float_format='%.10g')
    print(u.round(6).to_string())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=pool.map(one,[x for x in panels() if x[1]=='mqm']+list(older()))
        df=pd.DataFrame([x for batch in rows for x in batch],
                        columns='panel i j block eps t correct wrong gross stress'.split())
    df.to_csv('results/reflection_batches.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    report(df)

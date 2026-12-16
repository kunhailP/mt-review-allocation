"""Exploratory oracle calculation. No held-out labels enter actual audit decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import ndtr
from audit import sample, panels, Z

def ideal(h,r):
    a=np.sqrt(np.maximum(1.0-np.maximum(0,r)**2,1e-15))
    return np.where(h>=0,ndtr(h/a-Z)-ndtr(h-Z),0.)

def oracle(task):
    f,menu,i,j=task
    year,lp=f.stem.split('_',1)
    rng=np.random.default_rng([982213,int(year),sum(map(ord,lp)),i,j,1])
    with np.load(f) as d:
        mask=d['codes'][:,i]!=d['codes'][:,j]
        raw=d['values'][:,:,j]-d['values'][:,:,i]
        v=raw[:,mask]
        sys_r=np.corrcoef(d['values'][[0,2]].mean(1))[0,1]
    N=len(mask)
    M=mask.sum()
    u=v[[0,2]]
    y,x=u
    w=np.stack([y,x,y*y,x*x,x*y])
    total=w.sum(1)
    records=[]
    for block in range(12):
        k,perm,fair=sample(v,N,500,50,rng)
        m=perm[:,:50]
        seen=(w[:,m]*(np.arange(m.shape[1])<k[:,None])).sum(2)
        sy,sx,yy,xx,xy=total[:,None]-seen
        R=M-k
        n=np.minimum(R,50)
        sign=np.where(abs(seen[0])<1e-12,fair,-np.sign(seen[0]))
        delta=sign*(total[0]/N)
        denom=R.clip(1)
        vy=(yy-sy**2/denom).clip(0)
        vx=(xx-sx**2/denom).clip(0)
        cov=xy-sy*sx/denom
        corr=np.divide(cov,np.sqrt(vy*vx),out=np.zeros_like(cov),where=(vy>1e-12)&(vx>1e-12)).clip(-1,1)
        se=np.sqrt(R*(R-n)*vy/(N**2*n.clip(1)*(R-1).clip(1)))
        for eps in [.01,.02]:
            h=np.divide(eps-delta,se,out=np.zeros_like(delta),where=se>1e-12)
            records.append(dict(eps=eps,ideal=ideal(h,corr).mean(),precision=(corr.clip(min=0)**2).mean(),
                      aligned=(ideal(h,np.full(len(h),.21))).mean()))
    out=pd.DataFrame(records).groupby('eps').mean().reset_index()
    out['key']=f'{menu}_{f.stem}_{i}_{j}'
    out['sys_r']=sys_r
    out['r2']=np.corrcoef(raw[[0,2]])[0,1]**2
    out['distinct_r2']=np.corrcoef(u)[0,1]**2
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        o=pd.concat(ex.map(oracle,[x for x in panels() if x[1]=='mqm']))
    data=pd.read_csv('results/curves.csv.gz').query('budget == 50 and method == "COMET"')
    z=o.merge(data,on=['key','eps'],validate='1:1')
    assert len(z)==330
    z['net']=z['add']-z.lose
    z=z[['key','eps','net','r2','distinct_r2','precision','aligned','ideal','sys_r']]
    z.to_csv('results/geometry.csv',index=False,float_format='%.10g')
    print(z.mean(numeric_only=True))
    for part in [z,z[z.key.str.startswith(('mqm_24','mqm_25'))]]:
        print(part.corr(method='spearman',numeric_only=True).net)
        print(part.groupby('key').mean(numeric_only=True).corr(method='spearman').net)
        print(part.groupby(part.key.str.split('_').str[1:3].str.join('_')).mean(numeric_only=True).corr(method='spearman').net)
        v=part.pivot(index='key',columns='eps',values=['net','ideal'])
        d=v.xs(.02,level=1,axis=1)-v.xs(.01,level=1,axis=1)
        print('within pair',d.corr(method='spearman'),(d.net*d.ideal>0).sum(),len(d))

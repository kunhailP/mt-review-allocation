"""Supplementary finite-population check. Fixed look at up to 50 post-pilot items."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from audit import sample,panels

def bet(y,x,pilot,total_x,R,N,margin):
    # x is a pilot-fitted, clipped prediction of the oriented human advantage.
    seen_y=np.cumsum(y,axis=1)-y
    seen_x=np.cumsum(x,axis=1)-x
    rem=R[:,None]-np.arange(y.shape[1])
    bound=(N*margin-pilot-seen_y)/np.maximum(rem,1)
    centered=x-(total_x-seen_x)/np.maximum(rem,1)
    impossible=((rem>0)&(bound>1+1e-10)).any(axis=1)
    census=R<=y.shape[1]
    exact=(pilot[:,0]+np.where(rem>0,y,0).sum(1))/N<=margin+1e-12
    out=[]
    for adjust,penalty in [(0.,0.),(0.,.2),(centered,.2)]:
        stake=np.minimum(.9,.99/np.maximum(.01,1+penalty-bound))
        a=np.where(rem>0,stake*(bound-y+adjust),0)
        assert a.min()>-1
        evidence=np.log1p(a).sum(1)
        out.append(np.where(census,exact,impossible|(evidence>=np.log(10))))
    return np.array(out)

def run(job):
    (f,menu,i,j),blocks,size,seed=job
    year,lp=f.stem.split('_',1)
    rng=np.random.default_rng([seed,int(year),sum(map(ord,lp)),i,j,1])
    with np.load(f) as d:
        mask=d['codes'][:,i]!=d['codes'][:,j]
        diff=d['values'][:,:,j]-d['values'][:,:,i]
        v=diff[:,mask]
    M=mask.sum(); N=len(mask)
    true=v[0].sum()/N
    records=[]
    for b in range(blocks):
        k,perm,fair=sample(v,N,size,50,rng)
        R=M-k
        h=np.arange(min(50,M))[None,:]<k[:,None]
        yp=v[0,perm[:,:50]]*h
        xp=v[2,perm[:,:50]]*h
        sy=yp.sum(1); sx=xp.sum(1)
        sign=np.where(np.abs(sy)<1e-12,fair,-np.sign(sy))
        vx=(xp*xp).sum(1)-sx*sx/k.clip(1)
        vy=(yp*yp).sum(1)-sy*sy/k.clip(1)
        c=(xp*yp).sum(1)-sx*sy/k.clip(1)
        lam=np.divide(c,vx,out=np.zeros(size),where=(vx>1e-12)&(vy>1e-12)).clip(min=0)
        pred=np.clip(lam[:,None]*v[2],-.1,.1)
        total_x=pred.sum(1)-np.sum(np.clip(lam[:,None]*xp,-.1,.1),axis=1)
        idx=np.take_along_axis(perm,np.minimum(k[:,None]+np.arange(50),M-1),1)
        y=v[0,idx]
        x=np.take_along_axis(pred,idx,1)
        for eps in [.01,.02,0]:
            direction=sign if eps else np.full(size,np.sign(true))
            e=eps if eps else .9*abs(true)
            u=direction[:,None]
            issued=bet(u*y,u*x,u*sy[:,None],u*total_x[:,None],R,N,e)
            for j0,arm in enumerate(['human','matched_stake','COMET']):
                w=issued[j0]&(direction*true>e+1e-12)
                records.append((f.stem,i,j,b,eps,arm,size,int((issued[j0]&~w).sum()),int(w.sum())))
    return records
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    a=ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        rows=ex.map(run,[(x,24,250,16122026) for x in panels() if x[1]=='mqm'])
        t=pd.DataFrame([r for p in rows for r in p],columns=['panel','i','j','block','eps','method','trials','correct','wrong'])
    t.to_csv('results/bets.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(t.groupby(['eps','method'])[['correct','wrong']].mean()/250)

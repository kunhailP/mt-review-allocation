"""Matched audits. Outputs contain only panel identifiers, design parameters and aggregate statistics."""
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

GRID=np.array([10,15,20,25,35,50,70,100,140,200,280,400,560,800,1120,1600,2000])
METHODS=['human','chrF','COMET','MetricX','frozen','select']
Z=1.2815515655446004
def panels():
    for f in sorted(Path('data').glob('??_*.npz')):
        with np.load(f) as d:
            for menu in ['mqm','chrf']:
                idx=int(menu=='chrf')
                top=np.argsort(-d['values'][idx].mean(0),kind='stable')[:6]
                for i,j in itertools.combinations(sorted(top.tolist()),2):
                    yield f,menu,i,j

def moments(s,n):
    y,x,yy,xx,xy=s
    n=np.maximum(n,1)
    vy=np.maximum(0,yy-y*y/n)
    vx=np.maximum(0,xx-x*x/n)
    c=xy-x*y/n
    good=(vx>1e-12)&(vy>1e-12)
    slope=np.divide(c,vx,where=good,out=np.zeros_like(c)).clip(min=0)
    rho=np.divide(c,np.sqrt(vy*vx),where=good,out=np.zeros_like(c))
    return slope,rho,vy,vx,c

def sample(v,N,n,P,rng):
    # The count of distinct-output items in a uniform pilot is hypergeometric.
    # Permuting only those items avoids ever storing the known-zero items.
    M=v.shape[1]
    k=rng.hypergeometric(M,N-M,P,n)
    perm=rng.permuted(np.broadcast_to(np.arange(M),(n,M)),axis=1)
    fair=rng.choice([-1,1],n)
    return k,perm,fair

def simulate(v,N,P,B,rng,grid=GRID):
    M=v.shape[1]
    k,perm,fair=sample(v,N,B,P,rng)
    left=M-k
    t=np.minimum(left[:,None],grid)
    # rows = trials, columns = pilot and then cumulative fixed budgets
    idx=np.column_stack([k,k[:,None]+t])
    def sums(val):
        z=np.zeros((B,M+1))
        np.cumsum(val[perm],axis=1,out=z[:,1:])
        return np.take_along_axis(z,idx,axis=1)
    y=v[0]
    sy=sums(y); ss=sums(y*y)
    def pack(z):
        return np.stack([sums(a) for a in z])
    x=v[1:]
    allmom=(sy[None,:,:],pack(x),ss[None,:,:],pack(x**2),pack(x*y))
    pil=[a[:,:,:1] for a in allmom]
    full=[a[:,:,1:] for a in allmom]
    post=[a-b for a,b in zip(full,pil)]
    lam,rho,*_=moments(pil,k[:,None])
    fitted=moments(full,k[:,None]+t)[0]
    pick=np.argmax(rho[:,:,0],axis=0)
    _,_,vy,vx,c=moments(post,t)
    pilot=sy[:,:1]
    tie=np.abs(pilot)<1e-12
    # y = utility of j minus utility of i; candidate i implies sign +1
    sign=np.where(tie,fair[:,None],-np.sign(pilot))
    true=y.sum()/N
    pool=x.sum(1)[:,None,None]-pil[1]
    scale=np.maximum(t,1)
    unassisted=(pilot+left[:,None]*post[0][0]/scale)/N
    correction=(pool-left[:,None]*post[1]/scale)/N
    factor=left[:,None]*(left[:,None]-t)/N**2/(scale*np.maximum(t-1,1))
    assert np.all((t>=2)|(left[:,None]==t))
    def estimates(l):
        est=unassisted+l*correction
        se=np.sqrt(factor*np.maximum(0,vy-2*l*c+l*l*vx))
        return est,se
    def combine(a,b,c0):
        return np.stack([a,*b,c0[1],b[pick,np.arange(B)]])
    e,s=estimates(fitted)
    fe,fs=estimates(lam)
    est=combine(unassisted,e,fe)
    se=combine(np.sqrt(factor*vy[0]),s,fs)
    assert np.isfinite(est).all() and np.isfinite(se).all()
    if grid[-1]>=M:
        assert np.allclose(est[:,:,-1],true,atol=1e-9)
    return dict(est=est,se=se,truth=true,sign=sign,tie=tie,cost=P+k[:,None]+2*t,
                census=t==left[:,None],pick=pick)

def actions(res,eps,stress=False):
    g=res['truth']
    sign=(np.sign(g) if stress else res['sign'])
    margin=.9*abs(g) if stress else eps
    gain=sign*g
    upper=sign*res['est']+Z*res['se']
    act=upper<=margin+1e-12
    wrong=act & (gain>margin+1e-12)
    return dict(issue=act,correct=act&~wrong,wrong=wrong,cover=upper>=gain-1e-12,
                add=(act&~wrong)&~act[0],lose=act[0]&~wrong[0]&~act,
                w_add=wrong&~act[0],w_lose=wrong[0]&~act)

def one(task):
    (f,menu,i,j),seed,blocks,size,P,out=task
    year,lp=f.stem.split('_',1)
    code=1 if menu=='mqm' else 2
    rng=np.random.default_rng([seed,int(year),sum(map(ord,lp)),i,j,code])
    with np.load(f) as d:
        mask=d['codes'][:,i]!=d['codes'][:,j]
        diff=d['values'][:,:,j]-d['values'][:,:,i]
        assert np.all(diff[:,~mask]==0)
        v=diff[:,mask]
        name=d['sys']
    M=mask.sum(); N=len(mask)
    true=v[0].sum()/N
    if abs(true)<1e-12: raise ValueError('boundary test needs a nonzero gap')
    fixed=dict(panel=f.stem,menu=menu,i=i,j=j,a=name[i],b=name[j],N=N,M=M,
               gap=abs(true),comet_r=np.corrcoef(v[0],v[2])[0,1],mx_r=np.corrcoef(v[0],v[3])[0,1])
    stats=[]
    for block in range(blocks):
        res=simulate(v,N,P,size,rng)
        for ep in [.01,.02,0]:
            z=actions(res,ep,ep==0)
            table={k:a.sum(1).ravel().astype(np.int32) for k,a in z.items()}
            for k in ['cost','census']:
                table[k]=np.tile(res[k].sum(0),len(METHODS)).astype(np.int32)
            table.update(budget=np.tile(GRID,len(METHODS)),method=np.repeat(METHODS,len(GRID)),
                         eps=ep,block=block,trials=size)
            stats.append(pd.DataFrame(table))
        for k,val in [('tie',res['tie'].sum()),('best',(res['sign']*true<0).sum()),
                      ('pick_comet',(res['pick']==1).sum()),('pick_mx',(res['pick']==2).sum())]:
            fixed[k]=fixed.get(k,0)+int(val)/(blocks*size)
    key=f'{menu}_{f.stem}_{i}_{j}'
    pd.concat(stats,ignore_index=True).to_parquet(out/(key+'.parquet'),index=False)
    fixed['key']=key
    return fixed

def run(seed,blocks,size,P,jobs,out):
    out.mkdir(exist_ok=True,parents=True)
    todo=[(x,seed,blocks,size,P,out) for x in panels()]
    assert len(todo)==330
    with ProcessPoolExecutor(jobs) as ex:
        t=pd.DataFrame(ex.map(one,todo))
    t.to_csv(out/'pairs.csv',index=False)
    print(t.groupby('menu')[['gap','tie','best','pick_comet','pick_mx','comet_r','mx_r']].mean())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--seed',type=int,default=16122026)
    ap.add_argument('--blocks',type=int,default=24)
    ap.add_argument('--size',type=int,default=250)
    ap.add_argument('--pilot',type=int,default=50)
    ap.add_argument('--out',default='work/matched',type=Path)
    a=ap.parse_args()
    run(a.seed,a.blocks,a.size,a.pilot,a.jobs,a.out)

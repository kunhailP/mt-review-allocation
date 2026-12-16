"""Fixed-budget paired decision diagnostics and earlier-panel replication."""
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import ndtr
from audit import sample, Z, panels

# Legendre quadrature on [0,1] for the bivariate Gaussian lower-tail difference.
nodes, weights=np.polynomial.legendre.leggauss(40)
nodes=.5*(nodes+1)
weights=.5*weights*3*nodes**2
nodes=nodes**3  # Resolve the narrow boundary layer for nearly coincident limits.

def forecast(h,r):
    """Net change, gross switches and independent resampling with the same pilot."""
    h,r=np.broadcast_arrays(np.asarray(h,dtype=float),np.asarray(r,dtype=float))
    r=np.clip(r,0.,1.-1e-12)
    s=np.sqrt(1-r*r)
    a=h-Z
    b=h/s-Z
    p,q=ndtr(a),ndtr(b)
    angle=np.arcsin(r)
    u=.5*angle[...,None]*nodes
    # For corr = cos(theta), the Jacobian cancels sqrt(1-corr^2).
    term=((a+b)[...,None]/np.cos(u))**2+np.divide(
          (b-a)[...,None],np.sin(u),out=np.zeros_like(u),where=u>0)**2
    both=angle/np.pi*(np.exp(-term/8.)*weights).sum(axis=-1)
    return tuple(np.where(h>=0,x,0.) for x in (q-p,q-p+both,p+q-2*p*q))

def older():
    for f in sorted(Path('data').glob('21.*_*.npz')):
        with np.load(f) as d:
            top=np.argsort(-d['values'][0].mean(0),kind='stable')[:6]
            for i,j in itertools.combinations(sorted(top.tolist()),2):
                yield f,'mqm',i,j

def second_order(perm,k,rng):
    # Generate a new ordering of all residual indices conditional on this pilot.
    B,M=perm.shape
    slots=np.arange(M)[None,:]>=k[:,None]
    random_order=rng.permuted(np.broadcast_to(np.arange(M),perm.shape),axis=1)
    result=perm.copy()
    result[slots]=np.take_along_axis(perm,random_order,axis=1)[random_order>=k[:,None]]
    return result

def estimates(v,k,perm,N):
    """Direct evaluation on the first k + n items, human and metric columns."""
    B,M=perm.shape
    R=M-k
    n=R.clip(max=50)
    sub=perm[:,:100]
    j=np.arange(sub.shape[1])
    pilot=j<k[:,None]
    post=(~pilot)&(j<(k+n)[:,None])
    seen=pilot|post
    y=v[0,sub]
    x=v[1:,sub]
    def center(a,mask):
        return (a-(a*mask).sum(-1,keepdims=True)/mask.sum(1,keepdims=True).clip(1))*mask
    yc=center(y,seen)
    xc=center(x,seen)
    xx=(xc**2).sum(-1)
    lam=np.divide((xc*yc).sum(-1),xx,out=np.zeros_like(xx),
                  where=(xx>1e-12)&((yc**2).sum(1)>1e-12)).clip(0)
    lam=np.vstack([np.zeros(B),lam])
    slope=lam[...,None]
    py=(y*pilot).sum(1)
    base=py+R*(y*post).sum(1)/n.clip(1)
    adjust=v[1:].sum(1)[:,None]-(x*pilot).sum(-1)-R*(x*post).sum(-1)/n.clip(1)
    est=(base+lam*np.vstack([np.zeros(B),adjust]))/N
    residual=center(y,post)-slope*np.concatenate([np.zeros_like(x[:1]),center(x,post)])
    se=np.sqrt((residual**2).sum(-1)*R*(R-n)/n.clip(1)/(n-1).clip(1))/N
    return py,est,se

def oracle(v,N,k,perm,fair):
    M=v.shape[1]
    y,x=v[:2]
    w=np.stack([y,x,y*y,x*x,x*y])
    ix=perm[:,:50]
    seen=(w[:,ix]*(np.arange(ix.shape[1])<k[:,None])).sum(-1)
    sy,sx,yy,xx,xy=w.sum(1)[:,None]-seen
    R=M-k
    n=R.clip(max=50)
    vy=(yy-sy*sy/R.clip(1)).clip(0)
    vx=(xx-sx*sx/R.clip(1)).clip(0)
    c=xy-sy*sx/R.clip(1)
    r=np.divide(c,np.sqrt(vy*vx),out=np.zeros_like(c),where=(vy>1e-12)&(vx>1e-12))
    sd=np.sqrt(R*(R-n)*vy/n.clip(1)/(R-1).clip(1))/N
    truth=np.where(abs(seen[0])<1e-12,fair,-np.sign(seen[0]))*(y.sum()/N)
    values=[]
    for e in [.01,.02]:
        h=np.divide(e-truth,sd,out=np.full_like(sd,-1.),where=sd>1e-12)
        values.append(np.array(forecast(h,r)).mean(1))
    return np.array(values)

def simulate_pair(task):
    f,menu,i,j=task
    year,lp=f.stem.split('_',1)
    number={'21.news':2101,'21.tedtalks':2102}.get(year,year)
    def stream(seed):
        return np.random.default_rng([seed,int(number),sum(map(ord,lp)),i,j,1])
    with np.load(f) as d:
        mask=d['codes'][:,i]!=d['codes'][:,j]
        raw=d['values'][[0,2],:,j]-d['values'][[0,2],:,i]
        sys=d['sys']
    v=raw[:,mask]
    N=len(mask)
    M=mask.sum()
    truth=v[0].sum()/N
    assert abs(truth)>1e-12
    record=dict(key=f'mqm_{f.stem}_{i}_{j}',panel=f.stem,group='replication' if year.startswith('21.') else 'primary',
                N=N,M=M,a=sys[i],b=sys[j],gap=abs(truth),r2=np.corrcoef(raw)[0,1]**2)
    aux=stream(982213)
    alt=stream(7272747)
    def run(seed,shuffle,validation):
        rng=stream(seed)
        sh=stream(shuffle)
        rows=[]
        for b in range(24):
            k,p,fair=sample(v,N,250,50,rng)
            fake=np.vstack([v,sh.permutation(v[1])])
            py,est,se=estimates(fake,k,p,N)
            if validation:
                p2=second_order(p,k,alt)
                py2,e2,s2=estimates(v,k,p2,N)
                assert np.allclose(py2,py)
                est=np.vstack([est,e2[1]])
                se=np.vstack([se,s2[1]])
            sign=np.where(abs(py)<1e-12,fair,-np.sign(py))
            rows.append((est,se,sign))
        e,s,sign=(np.concatenate(z,axis=-1) for z in zip(*rows))
        diff=abs(truth)-np.sign(truth)*e
        crit=np.divide(diff,s,out=np.where(diff>1e-12,np.inf,-np.inf),where=s>1e-12)
        return e,s,sign,crit
    _,_,_,dev=run(810039,826620,False)
    cut=np.quantile(dev,.9,axis=1,method='higher').clip(0)
    assert np.isfinite(cut).all(),(record,cut)
    e,s,sign,crit=run(16122026,7909,True)
    model=np.mean([oracle(v,N,*sample(v,N,500,50,aux)) for _ in range(12)],axis=0)
    rows=[]
    for rule,z in [('nominal',np.full(3,Z)),('calibrated',cut)]:
        z=np.append(z,z[1])
        upper=sign*e+z[:,None]*s
        for index,eps in enumerate([.01,.02]):
            ok=sign*truth<=eps+1e-12
            issued=upper<=eps+1e-12
            correct=issued&ok
            bad=issued&~ok
            for m,method in [(1,'COMET'),(2,'shuffled'),(3,'redraw')]:
                def batch(x):
                    return x.reshape(24,250).mean(1)
                table=dict(block=np.arange(24),eps=eps,rule=rule,method=method,cut_h=z[0],cut_m=z[m],
                           pred_net=model[index,0],pred_gross=model[index,1],pred_redraw=model[index,2],
                           good=batch(ok),qh=batch(correct[0]),qm=batch(correct[m]),
                           added=batch(correct[m]&~correct[0]),lost=batch(correct[0]&~correct[m]),
                           wh=batch(bad[0]),wm=batch(bad[m]),stress_h=batch(crit[0]>z[0]),stress_m=batch(crit[m]>z[m]),
                           bind_h=batch(issued[0]),bind_m=batch(issued[m]))
                rows.append(pd.DataFrame(dict(**record,**table)))
    return pd.concat(rows,ignore_index=True)

def summarize(t):
    t['net']=t.added-t.lost
    t['gross']=t.added+t.lost
    t['harm']=t.wm-t.wh
    assert np.allclose(t.net,t.qm-t.qh)
    keys=['group','panel','key','a','b','eps','rule','method']
    c=t.groupby(keys).mean(numeric_only=True).drop(columns='block').reset_index()
    for name in ['added','lost','net','gross','wh','wm','qh','qm','bind_h','bind_m']:
        c[name]=np.rint(6000*c[name])/6000
    c['joint_floor']=(c.bind_h>=.5)&(c.bind_m>=.5)
    c['risk']=c.gap>c.eps+1e-12
    c.to_csv('results/joint.csv',index=False,float_format='%.10g')
    rates=['qh','qm','added','lost','net','gross','harm','wh','wm','stress_h','stress_m']
    groups=['group','rule','method']
    blocks=t.groupby(groups+['block'])[rates].mean()
    u=blocks.groupby(level=groups)
    from scipy.stats import t as student
    h=(u.std()*student.ppf(.975,23)/np.sqrt(24)).add_suffix('_half')
    table=u.mean().join(h).reset_index()
    table.to_csv('results/joint_summary.csv',index=False,float_format='%.10g')
    print(table[groups+['net','net_half','gross','wh','wm','stress_h','stress_m']].round(6).to_string(index=False))
    z=c.query('rule=="nominal" and method=="COMET"')
    for label,d in [('primary',z.query('group=="primary"')),('replication',z.query('group=="replication"')),
                    ('without_ru',z[z.panel.str.startswith('21.')&~z.panel.str.endswith('ru')])]:
        print(label,d.joint_floor.sum(),d.loc[d.joint_floor,'net'].mean())
        print(d[['net','gross','pred_net','pred_gross','r2']].corr('spearman').round(4))
        print(d.groupby('panel')[['net','gross','pred_net','pred_gross','pred_redraw']].mean().round(5))
        print('absolute deviations',abs(d.net-d.pred_net).mean(),abs(d.gross-d.pred_gross).mean())
    return c

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    path='results/joint_batches.csv.gz'
    if not args.summarize:
        tasks=[x for x in panels() if x[1]=='mqm']+list(older())
        assert len(tasks)==255
        with ProcessPoolExecutor(args.jobs) as pool:
            df=pd.concat(pool.map(simulate_pair,tasks),ignore_index=True)
        df.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    summarize(pd.read_csv(path))

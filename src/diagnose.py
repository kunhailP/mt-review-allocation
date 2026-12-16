"""Post-hoc calibration transfer, negative control and decision decomposition."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
from audit import panels,simulate,Z

ARMS=['human','COMET','MetricX','frozen','select','shuffled']
def simulate_pair(case):
    f,menu,i,j=case
    year,lp=f.stem.split('_',1)
    rng=np.random.default_rng([16122026,int(year),sum(map(ord,lp)),i,j,1])
    other=np.random.default_rng([7909,int(year),sum(map(ord,lp)),i,j,1])
    with np.load(f) as d:
        mask=d['codes'][:,i]!=d['codes'][:,j]
        v=(d['values'][:,:,j]-d['values'][:,:,i])[:,mask]
    z=[]
    for block in range(24):
        # The placeholder uses the same samples as every other arm.
        state=rng.bit_generator.state
        s=simulate(v,len(mask),50,250,rng,np.array([50]))
        fake=v.copy()
        other.shuffle(fake[2])
        replay=np.random.default_rng(0)
        replay.bit_generator.state=state
        a=simulate(fake,len(mask),50,250,replay,np.array([50]))
        assert np.array_equal(a['sign'],s['sign']) and np.allclose(a['est'][0],s['est'][0])
        z.append((np.vstack([s['est'][[0,2,3,4,5],:,0],a['est'][2,:,0]]),
                  np.vstack([s['se'][[0,2,3,4,5],:,0],a['se'][2,:,0]]),
                  s['sign'][:,0]))
    return (int(year),s['truth'],*[np.concatenate(x,axis=-1) for x in zip(*z)])

def analyze(cases):
    year,g,e,s,sign=[np.asarray(x) for x in zip(*cases)]
    test=year>=24
    stress=np.sign(g)[:,None,None]
    # sup at epsilon just below gap for a forced inferior candidate
    delta=abs(g[:,None,None])-stress*e
    # A zero-width bound rejects iff the estimated advantage is strictly below the true gap
    crit=np.divide(delta,s,out=np.where(delta>1e-12,np.inf,-np.inf),where=s>1e-12)
    dev=crit[~test].transpose(1,0,2).reshape(len(ARMS),-1)
    cut=np.quantile(dev,.9,axis=1,method='higher')
    assert np.isfinite(cut).all()
    tables=[]
    for label,zz in [('nominal',np.repeat(Z,len(ARMS))),('transport',cut)]:
        natural=sign[:,None,:]*e
        true=sign[:,None,:]*g[:,None,None]
        def rates(alt,spread):
            a=natural[:,alt,:]+zz[None,spread,None]*s[:,spread,:]
            val=[(a<=eps+1e-12)&(true<=eps+1e-12) for eps in [.01,.02]]
            err=[(a<=eps+1e-12)&(true>eps+1e-12) for eps in [.01,.02]]
            return np.mean(val,axis=0),np.mean(err,axis=0)
        q,w=rates(slice(None),slice(None))
        qh=q[:,0:1]
        point=.5*((rates(slice(None),[0])[0]-qh)+(q-rates([0],slice(None))[0]))
        boundary=(crit>zz[None,:,None]).astype(float)
        for group,p in [('all',np.ones(len(test),dtype=bool)),('early',~test),('late',test)]:
            z=pd.DataFrame({'critical':zz,'method':ARMS,'cohort':group,'rule':label})
            for k,arr in [('correct',q),('wrong',w),('net',q-qh),('point',point),('margin',q-qh-point),
                          ('harm',w-w[:,0:1]),('stress',boundary),('stress_delta',boundary-boundary[:,0:1])]:
                blocks=arr[p].reshape(p.sum(),len(ARMS),24,250).mean(axis=(0,3))
                z[k]=blocks.mean(1)
                z[k+'_half']=t.ppf(.975,23)*blocks.std(axis=1,ddof=1)/np.sqrt(24)
            tables.append(z)
    table=pd.concat(tables,ignore_index=True)
    table.to_csv('results/diagnostic.csv',index=False,float_format='%.10g')
    print(table.query('cohort=="late" or (cohort=="all" & rule=="nominal")')[['cohort','rule','method','critical','net','net_half','point','margin','stress','stress_delta','wrong']].round(6).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    a=ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        rows=list(ex.map(simulate_pair,[x for x in panels() if x[1]=='mqm']))
    analyze(rows)

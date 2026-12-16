"""Ex-post crossing stability and independent replication of the most negative cell."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit import GRID,simulate,actions
from summarize import crossing
def stable():
    t=pd.read_csv('results/curves.csv.gz')
    f=t[t.key.str.startswith('mqm_') & (t.eps>0)]
    s=f.set_index(['key','eps','method','budget'])
    u=s.issue.unstack('budget')
    cost=s.cost.unstack('budget').to_numpy()
    a=u.to_numpy()
    j10=crossing(a,cost)
    jstable=crossing(np.minimum.accumulate(a[:,::-1],axis=1)[:,::-1],cost)
    d=u.index.to_frame(index=False)
    d['j10']=j10
    d['sustained']=jstable
    d['recross']=jstable>j10+1e-7
    dh=d.query('method=="human"')[['key','eps','j10','sustained']].copy()
    t=d.merge(dh,on=['key','eps'],suffixes=('','_human'))
    for k in ('j10','sustained'):
        t['gain_'+k]=100*(1-t[k]/t[k+'_human'])
    t.to_csv('results/stability.csv',index=False)
    print(t.groupby('method').agg({'recross':'sum','gain_j10':'mean','gain_sustained':'mean'}))
    r=t.query('method=="COMET"').nsmallest(1,'gain_j10').iloc[0]
    print(r)
    print('dropping outlier',t.query('method=="COMET"').nlargest(329,'gain_j10').gain_j10.mean())
    return r
def repeat(r):
    pair=pd.read_csv('results/pairs.csv').set_index('key').loc[r.key]
    d=np.load('data/'+pair.panel+'.npz')
    i,j=pair.i,pair.j
    mask=d['codes'][:,i]!=d['codes'][:,j]
    v=(d['values'][:,:,j]-d['values'][:,:,i])[:,mask]
    print(pair.a,pair.b,'zeros',np.mean(v[0]==0))
    rng=np.random.default_rng(9874105)
    data=[]
    for _ in range(200):
        s=simulate(v,len(mask),50,500,rng)
        q=actions(s,r.eps)
        z=(s['se'][0]<1e-12)
        data.append(np.stack([s['cost'],q['issue'][0],q['issue'][2],z,
                              z&q['issue'][0],~z&q['issue'][0],q['cover'][0],q['cover'][2]]).mean(1))
    a=np.mean(data,axis=0)
    t=pd.DataFrame(a.T,columns='cost human COMET zero_se issued_zero issued_nonzero cover_h cover_c'.split())
    t['budget']=GRID
    t.to_csv('results/replay.csv',index=False)
    print(t.head(8))
    for curve in [a[1:3],np.minimum.accumulate(a[1:3,::-1],axis=1)[:,::-1]]:
        print(crossing(curve,a[[0,0]]))
if __name__=='__main__':repeat(stable())

"""Independently link archived Poisson cells to reconstructed WMT23 system gaps."""
from pathlib import Path
import numpy as np
import pandas as pd
d=Path('archive')
def read(tag):
    g=pd.read_csv(d/('S2_vs_S3_wmt23_n2000'+tag+'.csv'),dtype={'pair':str})
    return g.set_index(['lp','pair','eps']).sort_index()
def build():
    t=read('')
    for tag in ['', '_restricted','_restricted_tol']:
        a=read(tag)
        assert t.index.equals(a.index) and (a.informative==t.informative).all()
        assert np.allclose(a.D2,1-a.J_S2/a.J_S1)
        t['save'+tag]=1-a.J_S2/a.J_S1
    t=t.reset_index()
    rows=[]
    order=pd.read_csv(d/'menus.csv',dtype={'pair':str}).set_index(['lp','pair'])
    for r in t.itertuples():
        with np.load('data/23_'+{'ende23':'en-de','zhen23':'zh-en'}[r.lp]+'.npz') as f:
            u=dict(zip(f['sys'],f['values'][0].mean(0)))
        info=order.loc[(r.lp,r.pair)]
        g=abs(u[info.system0]-u[info.system1])
        assert abs(g-info.gap)<1e-10,(r.lp,r.pair,g,info.gap)
        rows.append(g)
    t['gap']=rows
    t['risk']=t.gap>t.eps
    t.to_csv('results/legacy.csv',index=False)
    for z in [t,t[t.informative]]:
        print(z.groupby('risk')[['save','save_restricted','save_restricted_tol']].agg(['mean','size']))
        print(z[['save','save_restricted','save_restricted_tol','G']].mean())
if __name__=='__main__': build()

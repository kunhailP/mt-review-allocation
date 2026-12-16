"""Aggregate rates over fixed cells. Simulated repeats are independent across pair x menu."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from audit import GRID, METHODS

root=Path('results')
rates=['issue','correct','wrong','cover','add','lose','w_add','w_lose','cost','census']
def crossing(a,x,target=.5):
    # a,x have one curve per row; interpolation only on allowed grid
    above=a>=target
    k=above.argmax(1)
    i=np.arange(len(k)); j=np.maximum(k-1,0)
    den=a[i,k]-a[i,j]
    dx=np.divide(target-a[i,j],den,where=den>0,out=np.zeros(len(a)))
    return np.where(above.any(1),x[i,j]+dx*(x[i,k]-x[i,j]),np.nan)
def read(path):
    pairs=pd.read_csv(path/'pairs.csv')
    data=[]
    for r in pairs.itertuples():
        d=pd.read_parquet(path/(r.key+'.parquet'))
        d['key']=r.key
        data.append(d)
    d=pd.concat(data,ignore_index=True)
    assert (d.issue==d.wrong+d.correct).all()
    assert (d.trials==250).all()
    assert len(d)==330*24*len(GRID)*3*len(METHODS)
    d['menu']=d.key.str.split('_',n=1).str[0]
    for k in ['key','menu','method']: d[k]=d[k].astype('category')
    return pairs,d
def write(df,name):
    df.to_csv(root/(name+'.csv'),index=False,float_format='%.10g')
def analyze(path):
    pairs,d=read(path)
    write(pairs,'pairs')
    group=['key','eps','method','budget']
    a=d.groupby(group,observed=True)[rates].sum()/6000
    cv=a.reset_index()
    cv.to_csv(root/'curves.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    correct=a.correct.unstack('method')
    assert np.allclose(correct.sub(correct.human,axis=0),(a['add']-a.lose).unstack('method'))
    wrong=a.wrong.unstack('method')
    assert np.allclose(wrong.sub(wrong.human,axis=0),(a.w_add-a.w_lose).unstack('method'))
    assert np.allclose(a.cost.unstack('method').std(axis=1),0)
    # Per-cell curves and costs
    U=a.issue.unstack('budget'); X=a.cost.unstack('budget')
    cells=U.index.to_frame(index=False)
    a1=U.to_numpy(); x=X.to_numpy()
    for floor in [10,25,50,100]:
        sel=GRID>=floor
        cells['j'+str(floor)]=crossing(a1[:,sel],x[:,sel])
        cells['bind'+str(floor)]=a1[:,sel][:,0]>=.5
    cells['j80']=crossing(a1,x,.8)
    cells['census_success']=a1[:,-1]
    cells=cells[cells.eps>0].merge(pairs[['key','panel','menu','gap','best']],on='key')
    assert np.allclose(cells.census_success,np.where(cells.gap<=cells.eps+1e-12,1,cells.best))
    h=cells[cells.method=='human'].copy()
    assert not cells.j10.isna().any()
    fcols=['j10','j25','j50','j100','bind50']
    cells=cells.merge(h[['key','eps']+fcols],on=['key','eps'],suffixes=('','_h'))
    cells['risk']=cells.gap>cells.eps+1e-12
    for floor in (10,25,50,100):
        k='j'+str(floor)
        cells['gain'+str(floor)]=100*(1-cells[k]/cells[k+'_h'])
    cells['both']=cells.bind50_h&cells.bind50
    cells['late']=cells.panel.str[:2].astype(int)>=24
    write(cells,'crossings')
    print(cells.groupby(['menu','method'],observed=True)[['gain10','gain25','gain50','gain100','both']].mean().round(4))
    print('J80 missing',h.j80.isna().sum(),h[h.menu=='mqm'].j80.isna().sum())
    # block-level paired intervals, preserving both eps and all methods
    d=d[d.budget.isin([10,25,50,100,200])].copy()
    d['scope']=np.where(d.eps==0,'boundary','natural')
    d['net']=d['add']-d.lose; d['harm']=d.w_add-d.w_lose
    d=d.merge(pairs[['key','gap','panel']],on='key')
    d['risk']=d.gap>d.eps+1e-12
    d['late']=d.panel.str[:2].astype(int)>=24
    d['c0']=1-(d['census']/d.trials)
    measure=rates+['net','harm']
    def byblock(df,category):
        by=['menu','scope','budget','method']
        w=df.groupby(by+['block'],observed=True)[measure].mean()/250
        mean=w.groupby(level=by,observed=True).mean()
        half=t.ppf(.975,23)*w.groupby(level=by,observed=True).std()/np.sqrt(24)
        frame=mean.join(half.add_suffix('_half')).reset_index()
        frame['category']=category
        return frame
    fs=[byblock(d,'all'),byblock(d[d.late],'late'),byblock(d[~d.late],'early')]
    fs.extend(byblock(d[d.risk==risk],label) for risk,label in [(True,'risk'),(False,'both_acceptable')])
    for eps in [.01,.02]:
        fs.append(byblock(d[d.eps==eps],str(eps)))
    z=pd.concat(fs,ignore_index=True)
    write(z,'matched')
    # Half-sample classification by first 3,000 draws at b=50, evaluation on remaining 3,000
    hh=d[(d.budget==50)&(d.method=='human')&(d.scope=='natural')&(d.block<12)]
    q=hh.groupby(['key','eps'],observed=True).issue.mean().reset_index()
    q['first']=q.issue>=125
    s=d[(d.budget==50)&(d.scope=='natural')&(d.block>=12)].merge(q[['key','eps','first']],on=['key','eps'])
    split=s.groupby(['menu','first','method','block'],observed=True)[measure].mean()/250
    split_mu=split.groupby(level=[0,1,2],observed=True).mean()
    split_err=split.groupby(level=[0,1,2],observed=True).std()*t.ppf(.975,11)/np.sqrt(12)
    split_mu=split_mu.join(split_err.add_suffix('_half'))
    split_mu['cells']=s.groupby(['menu','first','method'],observed=True).size()/12
    write(split_mu.reset_index(),'split')
    b=d[(d.budget==50)&(d.scope=='natural')]
    pan=b.groupby(['menu','panel','method'],observed=True)[measure].mean()/250
    write(pan.reset_index(),'panels')
    print(z.query('category=="all" & budget==50 & menu=="mqm"')[['scope','method','correct','wrong','net','net_half','harm','harm_half','add','lose','cover','census']].round(5).to_string(index=False))
    print(split_mu.reset_index().query('menu=="mqm" & method=="COMET"')[['first','cells','net','net_half','harm','add','lose']])
    # Compare the finite-sample check with matched normal audits
    bets=pd.read_csv(root/'bets.csv.gz')
    w=bets.merge(pairs[pairs.menu=='mqm'][['panel','i','j','key']],on=['panel','i','j'])
    w['scope']=np.where(w.eps==0,'boundary','natural')
    parts=w.groupby(['scope','block','method'])[['correct','wrong']].mean()/250
    base=parts.xs('human',level='method')
    for col in ['correct','wrong']:
        parts['delta_'+col]=parts[col]-base[col].reindex(parts.index.droplevel('method')).values
    g=parts.groupby(level=[0,2])
    report=g.mean().join((g.std()*t.ppf(.975,23)/np.sqrt(24)).add_suffix('_half'))
    write(report.reset_index(),'finite')
    print(report.round(6).to_string())
if __name__=='__main__': analyze(Path('work/matched'))

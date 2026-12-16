"""Check and reproduce the main joint-decision contrasts using shipped outputs only."""
from pathlib import Path
import numpy as np
import pandas as pd

def report():
    x=pd.read_csv('results/joint.csv').query('method=="COMET" and rule=="nominal"').copy()
    for name in ['net','gross']:
        x[name]=np.rint(x[name]*6000)/6000
    rows=[]
    for name,t in x.groupby('group'):
        for subset,frame in [('all',t),('only_one_acceptable',t[t.risk]),
                           ('exclude_ru',t[~t.panel.str.endswith('en-ru')]),
                           ('eps01',t[t.eps==.01]),('eps02',t[t.eps==.02])]:
            out=dict(group=name,scope=subset,cells=len(frame))
            for col in ['net','gross','added','lost','pred_net','pred_gross','pred_redraw','wm','wh']:
                out[col]=frame[col].mean()
            for col in ['wh','wm']:
                out[col+'_if_bad']=frame[col].sum()/(1-frame.good).sum()
            for target in ['net','gross']:
                p='pred_'+target
                out[target+'_mae']=(frame[target]-frame[p]).abs().mean()
                out[target+'_spearman']=frame[target].corr(frame[p],method='spearman')
                out[target+'_r2_spearman']=frame[target].corr(frame.r2,method='spearman')
                if subset=='all':
                    leave=[]
                    for panel in frame.panel.unique():
                        q=frame[frame.panel!=panel]
                        leave.append(q[target].corr(q[p],method='spearman'))
                    out[target+'_min_leave_panel']=min(leave)
                    out[target+'_max_leave_panel']=max(leave)
                    z=frame.pivot(index='key',columns='eps',values=[target,p])
                    d=z.xs(.02,axis=1,level=1)-z.xs(.01,axis=1,level=1)
                    d[target]=np.rint(d[target]*6000)
                    out[target+'_tolerance_change']=d[target].corr(d[p],method='spearman')
            rows.append(out)
    data=pd.DataFrame(rows)
    print(data[data.scope=='all'].T)
    data.to_csv('results/contrasts.csv',index=False,float_format='%.10g')
if __name__=='__main__': report()

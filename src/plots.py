"""Plots use only shipped aggregate tables. Run from the repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.6,'axes.spines.right':False,'axes.spines.top':False,
 'axes.edgecolor':'#84949f','axes.labelcolor':'#263540','xtick.color':'#263540','ytick.color':'#263540',
 'axes.titlesize':9.5,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':9,
 'legend.frameon':False,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.axisbelow':True})
def save(fig,name):
    fig.savefig('paper/'+name+'.pdf',metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.03)
    if name == 'queues':
        Path('docs').mkdir(exist_ok=True)
        fig.savefig('docs/review-allocation.png', dpi=210, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
def read(f):return pd.read_csv('results/'+f+'.csv')
H='#465368';C='#007873';X='#994106';G='#d3dce3'
fig,(a,b)=plt.subplots(1,2,figsize=(6.2,2.19),gridspec_kw={'wspace':.40})
d=read('replay').head(8)
a.axhline(50,color='#717b84',ls=':',lw=1.2)
a.fill_between(d.budget,100*d.issued_nonzero,100*d.human,color='#ccd4df')
for m,c,s in [('human',H,'o'),('COMET',C,'s')]:
    a.plot(d.budget,d[m]*100,'-'+s,color=c,ms=3.6,lw=1.5,label={'human':'Human','COMET':'+ COMET'}[m])
a.set(xticks=[10,25,50,70,100],xlabel='Additional pairs rated',ylabel='Audits issuing (%)',ylim=(37,69))
a.set_title('a   An early crossing reverses')
a.legend(loc='upper left',fontsize=7.8,borderaxespad=0)
a.annotate('50%',(95,50),xytext=(0,-11),textcoords='offset points',ha='center',fontsize=7.5,color=H)
c=read('crossings').query('menu=="mqm" and method=="COMET"')
v=pd.read_csv('results/curves.csv.gz').query('budget==50 and method=="COMET" and eps>0')
z=c.merge(v,on=['key','eps'])
b.axhline(0,color=H,ls=':',lw=1)
for val,col,lab,m in [(False,'#9ea9b6','Later crossing','^'),(True,C,'Both at floor','o')]:
    t=z[z.both==val]
    b.scatter((t.issue-t['add']+t.lose-t.w_add+t.w_lose)*100,(t['add']-t.lose)*100,s=10,alpha=.72,edgecolors='none',color=col,marker=m,label=lab)
b.axvline(50,c=H,ls=':',lw=1)
b.set(xlabel='Human issuance at 50 pairs (%)',ylabel='Net correct gain (pp)',xticks=[0,25,50,75,100])
b.set_title('b   Tied cost, different decisions')
b.legend(loc='upper left',fontsize=7.4,borderaxespad=0,handletextpad=.1)
save(fig,'crossing')
fig,(a,b)=plt.subplots(1,2,figsize=(6.2,2.03),gridspec_kw={'wspace':.4})
r=read('matched').query('menu=="mqm" and category=="all"')
for m,col,sh,l in [('COMET',C,'s','COMET'),('MetricX',X,'o','MetricX'),('frozen',H,'^','Frozen COMET')]:
    f=r.query('scope=="natural" and method==@m').sort_values('budget')
    a.errorbar(f.budget,f.net*100,yerr=f.net_half*100,marker=sh,c=col,lw=1.45,ms=3.6,capsize=1.8,label=l)
for m,col,sh,l in [('human',H,'o','Human'),('COMET',C,'s','+ COMET')]:
    f=r.query('scope=="boundary" and method==@m').sort_values('budget')
    b.plot(f.budget,f.wrong*100,marker=sh,c=col,lw=1.45,ms=4,label=l,ls='--' if m=='human' else '-')
for ax in [a,b]:
    ax.set_xscale('log')
    ax.set_xticks([10,25,50,100,200],labels=['10','25','50','100','200'])
    ax.minorticks_off()
    ax.grid(axis='y',lw=.55,c=G)
    ax.set_xlabel('Additional pairs rated')
a.set_ylabel('Net correct gain (pp)')
a.axhline(0,c=H,lw=.85,ls=':')
a.set_title('a   Pilot chooses the candidate')
a.legend(loc='lower right',fontsize=7.3,handlelength=1.45,labelspacing=.22)
b.set_ylabel('Wrong certificates (%)')
b.set_title('b   Inferior candidate imposed')
b.axhline(10,c='#45484e',lw=1,ls=':')
b.legend(loc='upper right',fontsize=7.7)
save(fig,'budget')

from geometry import ideal
fig,(a,b)=plt.subplots(1,2,figsize=(6.2,1.94),gridspec_kw={'wspace':.4})
h=np.linspace(0,5,500)
for r,col in [(.4,X),(.3,C),(.2,H)]:
    a.plot(h,100*ideal(h,r),color=col,lw=1.55,label=f'{r:.1f}')
a.set(xlabel='Distance to tolerance (human SEs)',ylabel='Ideal gain (pp)',xlim=(0,5))
a.legend(fontsize=7.6,loc='upper right',title='Correlation',title_fontsize=7.7,handlelength=1.5,labelspacing=.3)
a.set_title('a   Where precision helps')
data=read('geometry')
for ep,col,m in [(.01,C,'o'),(.02,X,'^')]:
    p=data[data.eps==ep]
    b.scatter(p.ideal*100,p.net*100,label=f'{ep:.2f}',alpha=.68,s=10,edgecolors='none',color=col,marker=m)
b.plot([0,6.6],[0,6.6],ls=':',color=H,lw=1.2)
b.set(xlabel='Ideal gain (pp)',ylabel='Simulated gain (pp)',xticks=[0,2,4,6],yticks=[0,2,4,6])
b.set_title('b   Oracle and observed gains')
b.legend(loc='upper left',title='Tolerance',title_fontsize=7.6,fontsize=7.5,labelspacing=.15,handlelength=1)
save(fig,'geometry')

# Coefficients symmetric about the optimum preserve variance but rotate the error.
t=read('reflection')
fig,(a,b)=plt.subplots(1,2,figsize=(6.25,2.10),gridspec_kw={'wspace':.42})
for ax,col,ylabel,title in [(a,'net','Net gain (pp)','a   Correct issuance gained'),
             (b,'gross','Switches (%)','b   Correct decisions changed')]:
    for group,clr,m,tag in [('primary',C,'o','WMT22–25'),('replication',X,'s','WMT21')]:
        sel=t[t.group==group]
        ax.errorbar(sel.t,100*sel[col],yerr=100*sel[col+'_half'],marker=m,ms=4,c=clr,
                    lw=1.6,capsize=2,ls='-' if m=='o' else '--',label=tag)
    ax.set_xticks([0,.5,1,1.5,2],labels=['0','0.5','1','1.5','2'])
    ax.axvline(1,ls=':',c=H,lw=1)
    ax.grid(axis='y',lw=.6,color=G)
    ax.set(xlabel='Multiplier of optimal slope',ylabel=ylabel)
    ax.set_title(title)
b.legend(loc='upper left',fontsize=7.7)
save(fig,'reflection')

d=read('joint').query('method=="COMET" & rule=="nominal"')
fig,(a,b)=plt.subplots(1,2,figsize=(6.25,2.16),gridspec_kw={'wspace':.42})
for ax,col,title in [(a,'gross','a   Total correct switches'),(b,'net','b   Net correct gain')]:
    unit=' (%)' if col=='gross' else ' (pp)'
    limit=max(d[col].max(),d['pred_'+col].max())*100+.25
    ax.plot([0,limit],[0,limit],ls=':',c=H,lw=1.1)
    for group,clr,m,tag in [('primary',C,'o','WMT22–25'),('replication',X,'^','WMT21')]:
        sel=d[d.group==group]
        ax.scatter(sel['pred_'+col]*100,sel[col]*100,label=tag,marker=m,s=10,alpha=.65,c=clr,linewidths=0)
    ax.set(xlabel='Gaussian forecast'+unit,ylabel='Observed'+unit)
    ax.set_title(title)
a.legend(loc='upper left',fontsize=7.6,handlelength=1,handletextpad=.2)
save(fig,'joint')

# Review allocation and recovery. Plot exact counts as shares of all wrong approvals.
data=read('transfer').query('menu=="mqm" & selection=="all" & method=="COMET_sign"').set_index('group')
fig,(a,b)=plt.subplots(1,2,figsize=(6.3,2.02),gridspec_kw={'wspace':.38,'width_ratios':[1,1.18]})
yr=['WMT22-25','WMT21','WMT20']
labs=['22–25','21','20']
colors=[C,'#93c5bf','#dedfe3']
for y,g in enumerate(yr):
    d=data.loc[g]
    v=np.array([d.disputed_errors,d.local_max-d.disputed_errors,d.errors-d.local_max])/d.errors*100
    start=0
    for ix,t in enumerate(v):
        a.barh(y,t,left=start,height=.60,color=colors[ix])
        a.text(start+t/2,y,f'{t:.0f}',color='white' if ix==0 else '#19374a',ha='center',va='center',fontsize=8)
        start+=t
a.set_yticks(range(3),labs)
a.set_xlim(0,100)
a.invert_yaxis()
a.set(xlabel='Share of wrong approvals (%)',title='a   Limits of local review')
for y,g in enumerate(yr):
    d=data.loc[g]
    yy=np.array([d.disputed_errors,d.local_hits,d.pool_hits])/d.errors*100
    b.plot(yy,[y]*3,color='#acb8bc',lw=1.6,zorder=1)
    for val,c0,m in zip(yy,[H,C,X],['o','s','^']):
        b.scatter(val,y,color=c0,s=26,marker=m,edgecolors='white',lw=.4,zorder=3)
b.set_yticks(range(3),labs)
b.set(xlabel='Error recall (%)',title='b   Same number of reviews',xlim=(9,35),ylim=(2.45,-.48))
b.grid(axis='x',color=G,lw=.6)
for ax in [a,b]: ax.tick_params(axis='y',length=0)
save(fig,'queues')

data=read('followup_panels').query('menu=="mqm"').pivot(index='group',columns='method',values='recall').dropna(subset=['human'])
labels=['20 en–de','20 zh–en','21 news en–de','21 news en–ru','21 news zh–en','21 TED en–de','21 TED en–ru','21 TED zh–en','22 en–de','22 en–ru','22 zh–en','23 en–de','23 he–en','23 zh–en','24 en–es','24 ja–zh','25 en–ko','25 ja–zh']
assert len(data)==len(labels)
fig,axes=plt.subplots(1,2,figsize=(6.35,3.18),gridspec_kw={'wspace':.09})
for ix,(ax,method,title) in enumerate(zip(axes,['COMET_gap','COMET_sign'],['a   Rank by COMET gap','b   Use COMET order first'])):
    vals=(data[method]-data.human).to_numpy()*100
    y=np.arange(len(vals))
    ax.barh(y,vals,color=np.where(vals>=0,C,X),height=.63)
    ax.set(xlim=(-38,66),xticks=[-30,0,30,60],ylim=(17.6,-.6),title=title,xlabel='Change in recall (pp)')
    ax.set_yticks(y,labels if not ix else [])
    ax.tick_params(axis='y',length=0,labelsize=7.0)
    ax.axvline(0,c=H,lw=.65)
    ax.grid(axis='x',color=G,lw=.6)
save(fig,'panels')

# Within-year changes at the dispute budget, then the allocation behind the WMT24 loss.
r = read('allocation').query('method=="MetricX_gap"').set_index('period')
p = read('allocation_panels').query('method=="MetricX_gap"').set_index('panel')
fig,(a,b) = plt.subplots(1,2,figsize=(6.45,2.30),gridspec_kw={'wspace':.38})
a.axvline(0,color=H,lw=.85)
periods=['22','23','24','25','22-25']
for i,yr in enumerate(periods):
    v = r.loc[yr]
    a.errorbar(v.pooled_diff, i, xerr=v.pooled_half, color=H if i==4 else (C if v.pooled_diff>0 else X),
               marker='D' if i==4 else 'o', ms=4, capsize=2, lw=1.5)
a.set_yticks(range(5),['2022','2023','2024','2025','All'])
a.set(xlim=(-12,17), xticks=[-10,-5,0,5,10,15], ylim=(4.5,-.6), xlabel='Change in recall (pp)',
      title='a   Effect of pooling by year')
a.axhline(3.5,ls=':',color=H,lw=.7)
panel = p.loc[['24_en-de','24_en-es','24_ja-zh']]
for i,(col,clr,label) in enumerate([('slots',H,'Local'),('assigned',C,'Pooled'),('errors',X,'Errors')]):
    b.barh(np.arange(3)+(i-1)*.23,100*panel[col]/panel[col].sum(),height=.19,color=clr,label=label)
b.set_yticks(range(3),['en–de','en–es','ja–zh'])
b.set(xlim=(0,100),ylim=(2.48,-.92),xlabel='Share of WMT24 total (%)',title='b   Where the slots go in 2024')
b.legend(loc='upper right',fontsize=6.8,ncol=3,handlelength=.85,handletextpad=.35,columnspacing=.8)
for axis in (a,b):
    axis.grid(axis='x',color=G,lw=.6)
    axis.tick_params(axis='y',length=0)
fig.savefig('docs/metricx.png',dpi=200,bbox_inches='tight',pad_inches=.12)
save(fig,'metricx')

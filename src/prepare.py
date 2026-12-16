"""Read a pinned WMT archive without extracting arbitrary paths."""
from pathlib import Path
import argparse, hashlib, io, tarfile
import numpy as np
import pandas as pd

SHA='6708eec9aaa8a9deca5e370bdd0e23db4881aeca129f29d5281575eaa66c7e10'
PANELS={22:['en-de','en-ru','zh-en'],23:['en-de','he-en','zh-en'],
        24:['en-de','en-es','ja-zh'],25:['en-ko_KR','ja-zh_CN']}
OLD={'21.news':['en-de','en-ru','zh-en'],'21.tedtalks':['en-de','en-ru','zh-en']}
EXTRA={'20.mqm':['en-de','zh-en']}
def directory(y):
    return 'wmt20' if y=='20.mqm' else f'wmt{y}'
def suffix(y):
    return 'ref' if y=='20.mqm' else 'refA'
def metrics(year):
    if year=='20.mqm': return ['chrF','COMET']
    if year in OLD: return ['chrF','COMET-DA_2021']
    return ['chrF', {22:'COMET-22',23:'COMET',24:'COMET-22',25:'COMET22'}[year],
            {22:'metricx_xxl_MQM_2020',23:'MetricX-23',24:'MetricX-24',25:'MetricX-25'}[year]]
def unpack(path, dest):
    with open(path,'rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('Unexpected archive. Use the pinned snapshot.')
    names=set()
    dirs={directory(y):lps for y,lps in (PANELS|OLD|EXTRA).items()}
    for y,lps in (PANELS|OLD|EXTRA).items():
        for lp in lps:
            case=f'mt-metrics-eval-v2/{directory(y)}/'
            names.add(case+'human-scores/'+lp+'.mqm.seg.score')
            for m in metrics(y):
                names.add(case+'metric-scores/'+lp+'/'+m+'-'+suffix(y)+'.seg.score')
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            p=Path(member.name)
            if not member.isfile() or p.is_absolute() or '..' in p.parts:continue
            if member.name not in names and not (len(p.parts)==5 and p.parts[0]=='mt-metrics-eval-v2' and p.parts[1] in dirs and p.parts[2]=='system-outputs' and p.parts[3] in dirs[p.parts[1]] and p.suffix=='.txt'): continue
            target=dest/p
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
def scores(f):
    df=pd.read_csv(f,header=None,names=['system','score'],sep=r'\s+' if 'wmt20' in f.parts else '\t',keep_default_na=False,na_values=['None','nan',''])
    return df.set_index([df.groupby('system').cumcount(),'system']).score.unstack('system')
def panel(root,y,lp):
    base=root/directory(y)
    s=scores(base/'human-scores'/f'{lp}.mqm.seg.score').dropna(axis=1,how='all')
    s=s.loc[:,~s.columns.str.contains('^ref|MBR|bestmbr|synthetic|^metricsystem')].dropna()
    n,k=s.shape
    assert k>=6 and n>50
    texts=[]
    for sys in s.columns:
        lines=(base/'system-outputs'/lp/(sys+'.txt')).read_text().split('\n')
        texts.append([lines[i] for i in s.index])
    codes=np.array([np.unique(row,return_inverse=True)[1] for row in zip(*texts)])
    if y in OLD and lp=='en-ru':
        arrays=[np.clip(s.to_numpy(float)/100,0,1)-1]
    else:
        assert s.max().max()<=0
        arrays=[np.clip(s.to_numpy(float),-25,0)/25]
    for m in metrics(y):
        path=base/'metric-scores'/lp/f'{m}-{suffix(y)}.seg.score'
        arrays.append(scores(path).loc[s.index,s.columns].to_numpy(float))
    values=np.stack(arrays)
    assert np.isfinite(values).all(), (lp,np.isnan(values).sum(axis=(1,2)))
    for i in range(n):
        for key in np.unique(codes[i]):
            mask=codes[i]==key
            if mask.sum()>1:
                values[:,i,mask]=values[:,i,mask].mean(1,keepdims=True)
    return dict(sys=np.array(s.columns.tolist()),codes=codes,values=values,seg=s.index.to_numpy()+1)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    args=ap.parse_args()
    root=Path('data')
    unpack(args.archive,root)
    for y,lps in (PANELS|OLD|EXTRA).items():
        for lp in lps:
            d=panel(root/'mt-metrics-eval-v2',y,lp)
            np.savez_compressed(root/f'{y}_{lp}.npz',**d)
            print(y,lp,d['codes'].shape,d['sys'][np.argsort(-d['values'][0].mean(0))[:6]])

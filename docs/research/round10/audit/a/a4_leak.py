# 앞날 값을 흔든 뒤 특징을 다시 만들어 견줌. 또 저장된 frame10과 원본 재생성이 같은지
import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import frame10 as F, pandas as pd, numpy as np
w=Path('/home/user/w'); s=pd.read_parquet(w/'base/series8.parquet'); m=pd.read_csv(w/'base/series_meta.csv')
F.cities=lambda k,series: pd.concat([F.own_features(g.set_index('date').x).assign(key=k_).rename_axis('date').reset_index() for k_,g in series.groupby('key',sort=False)],ignore_index=True)
a=F.build(s,m,None); d=pd.Timestamp('2024-06-30')
t=s.copy(); i=t.date>d; rng=np.random.default_rng(1)
for c in ('x','mid','seoul'): t.loc[i,c]=t.loc[i,c]+rng.normal(0.3,.5,i.sum())
t.loc[i,'spread']*=3; t.loc[i&t.heads.notna(),'heads']*=rng.uniform(.2,3,(i&t.heads.notna()).sum())
b=F.build(t,m,None); t2=s[s.date<=d]; c=F.build(t2,m,None)
b.to_parquet('frame_perturbed.parquet')
old=pd.read_parquet(w/'r10/frame10.parquet')
def cmp(x,y,n):
    z=x[x.date<=d].merge(y[y.date<=d],on=['key','date'],suffixes=('','_z')); bad={}
    for q in x.columns:
        if q in('key','date','cat','kind') or q+'_z' not in z: continue
        u,v=z[q],z[q+'_z']
        if str(u.dtype).startswith('datetime'): k=(u!=v).sum()
        else: k=(~np.isclose(u.astype(float),v.astype(float),atol=1e-7,equal_nan=True)).sum()
        if k: bad[q]=int(k)
    print(n,len(z),{k:v for k,v in bad.items() if not k.startswith('y_')},'| y:',{k:v for k,v in bad.items() if k.startswith('y_')})
    return z
cmp(old,a,'저장본 대 재생성(도시 특징 빼고)'); z=cmp(a,b,'앞날 흔들기')
for t_ in ('d1','d7','d30','d45','a30','m0','m1','m3','m12'):  # known 안에 든 정답이 앞날에 흔들리는가
    q=z[z['known_'+t_]<=d]; print(t_,'known<=D인데 정답 바뀐 줄',int((~np.isclose(q['y_'+t_],q[f'y_{t_}_z'],equal_nan=True)).sum()),'/',len(q))
cmp(a,c,'앞날 잘라내기')

import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8',R+'r7']
import market10 as X, pandas as pd, numpy as np, re, inspect
w=Path('/home/user/w'); d=X.read(w/'data/raw'); g=X.daily(d); g.to_parquet('daily.parquet'); print(len(g),g.date.max())
v0=pd.read_csv(w/'r10/market_value.csv'); v=X.value(g,w); print('재현',np.abs(v.select_dtypes(float).to_numpy()-v0.select_dtypes(float).to_numpy()).max())
src=inspect.getsource(X.value).replace('s = e.assign(a=(e.y - e.p).abs()).groupby("key").a.mean()','s = e[e.known < "2022-01-01"].assign(a=(e.y - e.p).abs()).groupby("key").a.mean()')
src=src.replace('size = e.key.map(s).to_numpy()','size = e.key.map(s).fillna(s.median()).to_numpy()'); ns=dict(X.__dict__); exec(src,ns); u=ns['value'](g,w)
print('원래\n',v[v.key=='전체'].round(3).to_string(),'\n품목별 크기를 2021년까지로만\n',u[u.key=='전체'].round(3).to_string())
# 자기 말대로 12일 늦게 알 때의 물량 예측
s2=inspect.getsource(X.volume_fc).replace('m = np.log(kg.rolling(n, min_periods=max(3, n // 3)).mean())','m = np.log(kg.rolling(n, min_periods=max(3, n // 3)).mean()); mk = m.shift(VLAG)').replace('m28 = np.log(kg.rolling(28, min_periods=9).mean())','m28 = np.log(kg.rolling(28, min_periods=9).mean()).shift(VLAG)').replace('"recent": m,','"recent": mk,')
ns=dict(X.__dict__); exec(s2,ns); a,b=X.volume_fc(g),ns['volume_fc'](g); f0=pd.read_csv(w/'r10/market_fc.csv'); print('fc 재현',np.abs(a.mean3-f0.mean3).max())
C=['recent','last_year','ly_x_recent','mean3']; print(a.groupby(['scope','days'])[C].mean().round(1).to_string(),'\n12일 지연\n',b.groupby(['scope','days'])[C].mean().round(1).to_string()); z=a.merge(b,on=['key','scope','days'],suffixes=('','_l')); print('mean3 배율',(z.mean3_l/z.mean3).groupby(z.days).median())

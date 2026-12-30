import pandas as pd,numpy as np
b=pd.read_parquet('/home/user/w/r10/bands10.parquet'); b=b[b.lo80.notna()&(b.date>='2022-01-01')]
bad=(b.lo90>b.lo80+1e-6)|(b.hi90<b.hi80-1e-6)|(b.lo80>b.lo50+1e-6)|(b.hi80<b.hi50-1e-6); print('과거 시험 범위 뒤집힘 %',round(bad.mean()*100,2),b[bad].groupby('target').size().to_dict())
out=(b.p<b.lo50)|(b.p>b.hi50); print('예측이 50% 밖 %',round(out.mean()*100,2))
r=pd.read_csv('H2/history/stale_ratio.csv').set_index(['target_name','gap_days']).ratio.unstack(); print(r[[0,1,3,5,10,15]].round(2))

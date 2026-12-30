# 앞날(2024-07~)을 흔든 표로 2024년 모델을 새로 배워 2024 상반기 예측을 저장된 walk와 견줌
import sys; from pathlib import Path
R='/home/user/farmprice/scripts/research/'; sys.path[:0]=[R+'r10',R+'r9',R+'r8']
import model10 as M, pandas as pd, numpy as np
f=pd.read_parquet('frame_perturbed.parquet')
for t in sys.argv[1:]:
    d=M.table(f,t); st=pd.Timestamp('2024-01-01')
    a=d[d.y.notna()&(d.known<st)]; b=d[(d.date>=st)&(d.date<='2024-06-30')]
    p=b[['key','date']].join(M.Bundle(t).fit(a).predict(b)); w=pd.read_parquet(f'/home/user/w/r10/walk/{t}.parquet'); z=p.merge(w,on=['key','date'],suffixes=('','_w'))
    print(t,len(a),'학습 정답 최대 known',a.known.max().date(),len(z),{c:float((z[c]-z[c+'_w']).abs().max()) for c in M.EXPERTS},flush=True)

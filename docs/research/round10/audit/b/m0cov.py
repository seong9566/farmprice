import pandas as pd, numpy as np, json
W='/home/user/w/r10/walk/'; EX=['lgb','lgbr','rid','krid']
d={t:pd.read_parquet(W+t+'.parquet').assign(p=lambda q:q[EX].mean(axis=1)).dropna(subset=['y','p']) for t in('m0','m1')}
for t in d: d[t]=d[t][d[t].date>='2022-01-01']
g=json.load(open('t/Y/service/latest.json')) ; led=[json.loads(l) for l in open('t/Y/ledger/forecasts.jsonl')]
b={r['series']:(np.log(r['interval']['80'][0]/r['prices']['serve']),np.log(r['interval']['80'][1]/r['prices']['serve'])) for r in led if r['kind']=='price' and r['target_name']=='m0' and r['issued_at'][:10]=='2027-01-01' and 'interval' in r}
m=d['m1']; e=m[m.date==m.groupby(['key',m.date.dt.to_period('M')]).date.transform('max')]; e=e[e.key.isin(b)]
err=e.y-e.p; lo=e.key.map(lambda k:b[k][0]); hi=e.key.map(lambda k:b[k][1]); ok=(err>=lo)&(err<=hi); print('전달 마지막 조사일에 낸 다음 달 예측이 1월1일에 표시된 m0의 80% 폭에 든 비율',round(ok.mean()*100,1),len(ok), 'mape',round((np.exp(-err)-1).abs().mean()*100,2))
z=d['m0'];z=z[z.key.isin(b)]; er=z.y-z.p; print('m0 전체 날짜 비율',round(((er>=z.key.map(lambda k:b[k][0]))&(er<=z.key.map(lambda k:b[k][1]))).mean()*100,1),'mape',round((np.exp(-er)-1).abs().mean()*100,2))
for k in('onion','pork','tomato','apple'): print(k,'m0 표시 mape 대상 오차',round((np.exp(-er[z.key==k])-1).abs().mean()*100,2),'월초(전달 자료) 실제',round((np.exp(-err[e.key==k])-1).abs().mean()*100,2),'포함',round(ok[e.key==k].mean()*100))
# d1: 실제 2일 거리에서 표시된 80%의 포함률
import sys; sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')

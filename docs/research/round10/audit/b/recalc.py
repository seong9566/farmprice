# 서비스 값 다시 계산: 엔진의 predict/rows를 쓰지 않고 모델 파일+choice10+keep10에서 직접
import sys; sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
H=Path('/home/user/audit_b/H0'); R=Path('/home/user/farmprice/scripts/research/r10')
j=json.loads((H/'service/latest.json').read_text()); print(j['issued_at'],len(j['forecasts']))
L=[json.loads(x) for x in (H/'ledger/forecasts.jsonl').open()]
lat={(r['series'],r.get('basis'),r['target_name']):r for r in j['forecasts']}
bad=sum(lat[(r['series'],r.get('basis'),r['target_name'])]['predicted_price']!=r['prices'].get('serve',r['prices']['final10']) for r in L); print('ledger vs service mismatch',bad,len(L))
P=[r for r in L if r['kind']=='price']
print(pd.Series([m for r in P for m in r['prices']]).value_counts().to_dict())
print(pd.Series([(r['final_model']) for r in P]).value_counts().to_dict())
print(pd.Series([(r['observed_at'],r['data_age_days'],r['data_state'],r['future_status']) for r in P]).value_counts().head(12))
no=[r for r in P if 'interval' not in r]; print('no interval',len(no),sorted({(r['series']) for r in no}))
print('past_mape missing',sum(r.get('past_mape') is None for r in j['forecasts']), sorted({r['series'] for r in j['forecasts'] if r.get('past_mape') is None}))
# order violations / served outside interval
print('serve outside 80',sum(not(r['interval']['80'][0]<=r['prices']['serve']<=r['interval']['80'][1]) for r in P if 'interval' in r))
for r in P:
    if r['series'] in('onion','pork','rice') : print(r['series'],r['target_name'],r['target_start'],r['target_end'],r['final_model'],{k:round(v) for k,v in r['prices'].items()},r.get('interval',{}).get('80'),lat[(r['series'],None,r['target_name'])]['past_mape'])

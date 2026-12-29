import pandas as pd,numpy as np,json
b=pd.read_parquet('/home/user/w/r10/bands10.parquet'); b=b[(b.space=='pool')&b.lo80.notna()&(b.date>='2022-01-01')&(b.date<='2026-11-30')&b.y.notna()]
k=pd.read_csv('/home/user/farmprice/scripts/research/r10/keep10.csv'); N={"d1":"D1","d3":"D3","d7":"D7","d14":"D14","d30":"D30","a7":"A7","a30":"A30","m0":"CM","m1":"NM","m2":"M2","m3":"M3","m6":"M6","m12":"M12"}
k=k[k.serve=='now'].assign(target=k.target_name.map(N)); z=b.merge(k[['key','target']],on=['key','target'])
z['own']=z.y.between(z.lo80,z.hi80); z['now80']=z.y.between(z.lo80-z.p,z.hi80-z.p); z['own50']=z.y.between(z.lo50,z.hi50); z['now50']=z.y.between(z.lo50-z.p,z.hi50-z.p)
print('유지(now) 칸',len(k),z[['own','now80','own50','now50']].mean().mul(100).round(1).to_dict(),'줄',len(z)); g=z.groupby(['key','target'])[['own','now80']].mean()*100; print('75~85% 칸 비율',(g.apply(lambda c:c.between(75,85)).mean()*100).round(1).to_dict()); print(g.sort_values('now80').head(8).round(0).to_string())
L=[json.loads(x) for x in open('H2/ledger/forecasts.jsonl')]; p=[r for r in L if r['kind']=='price']; w=[r for r in p if r['final_model']=='now']
bad=[(r['series'],r['target_name'],r['p_up'],r['p_flat'],r['p_down'],r['interval']['80'],r['prices']['serve']) for r in w if 'p_up' in r and max(r['p_up'],r['p_down'])>.5]
print('현재가 유지 줄',len(w),'그중 상승·하락 확률이 절반 넘음',len(bad)); [print(x) for x in bad]
print('어느 쪽이든 서비스 방향과 확률 반대', sum((r['prices']['serve']>r['current_price']*1.03 and r['p_down']>r['p_up']) or (r['prices']['serve']<r['current_price']*.97 and r['p_up']>r['p_down']) for r in p if 'p_up' in r))
print(pd.Series([r['final_model'] for r in p]).value_counts().to_dict())
# 엔진 폭(c10 오차)과 최종(p10,g10) 폭
c=pd.read_csv('/home/user/farmprice/scripts/research/r10/choice10.csv'); print(c[c.space=='pool'].final.value_counts().to_dict())

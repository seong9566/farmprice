from common import *
L=[json.loads(x) for x in open('H2/ledger/forecasts.jsonl')]; e=E.Engine(Path('H2'),at('2026-12-29'))
print(match(Path('H2'),e), pd.Series([r['kind'] for r in L]).value_counts().to_dict(), len({r['forecast_id'] for r in L}))
bad=[]
for r in L:
    i=r.get('interval'); s=r['prices'].get('serve',r['prices']['final10']); k=(r['series'],r['target_name'],r.get('basis'))
    if i:
        o=[i['90'][0],i['80'][0],i['50'][0],i['50'][1],i['80'][1],i['90'][1]]
        if o!=sorted(o): bad.append(('범위 순서',k,o))
        if not i['80'][0]<=s<=i['80'][1]: bad.append(('serve가 80% 밖',k,s,i['80']))
        if not i['50'][0]<=s<=i['50'][1]: bad.append(('serve가 50% 밖',k,s,i['50']))
    elif r['kind']=='price': bad.append(('범위 없음',k))
    if r['kind']=='price' and r.get('past_mape') is None: bad.append(('과거오차 없음',k,r['accuracy_note']))
    if r['kind']=='cut' and r.get('past_mape') is None: bad.append(('부분육 과거오차 없음',k))
    if r['target_start']>r['target_end'] or (r['future_status']=='순수 미래')!=(r['target_start']>r['issued_at'][:10]) : bad.append(('기간·상태',k,r['target_start'],r['future_status']))
    if r['scoreable_from']<=r['target_end'] or r['observed_at']>=r['issued_at'][:10]: bad.append(('날짜',k))
    if 'p_up' in r and abs(r['p_up']+r['p_flat']+r['p_down']-1)>.0021: bad.append(('확률합',k))
    if not .3<s/r['current_price']<3.5: bad.append(('큰 변화',k,s,r['current_price']))
    if not np.isfinite(list(r['prices'].values())).all(): bad.append(('nan',k))
    if r['final_model'] not in r['prices'] and r['kind']=='price': bad.append(('이름표',k,r['final_model']))
    if r['kind']=='price' and abs(r['prices'].get(r['final_model'],s)/s-1)>1e-4: bad.append(('이름표 값',k,r['final_model'],r['prices'][r['final_model']],s))
b=pd.Series([x[0] for x in bad]).value_counts(); print(b.to_dict())
for n in b.index: print(n,[x[1:] for x in bad if x[0]==n][:8])
print(pd.Series([(r['basis'],r['future_status']) for r in L if r['kind']=='cut']).value_counts().to_dict(), pd.Series([r.get('data_state') for r in L]).value_counts().to_dict(), pd.Series([r['data_age_days'] for r in L]).value_counts().to_dict())
s,m=e.series(); x={k:g.set_index('date').x.sort_index() for k,g in s.groupby('key')}
o=pd.read_csv('H2/history/oos_live.csv',parse_dates=['date']); q=pd.read_parquet('H2/history/oos.parquet'); print('oos max',q.date.max(),q.columns.tolist(),'live',len(o),o.date.min(),o.date.max())
u=o[o.date>q.date.max()]; print('oos 뒤 줄',u.groupby('date').key.nunique().to_dict())
f=e.frame(s,m); f.to_parquet('full.parquet')
import model10 as M
n=0;ex=[]
for t,g in u.groupby('target'):
    y=M.table(f,t)[['key','date','y','known']]; j=g.merge(y,on=['key','date']); j=j[j.known<'2026-12-29'].dropna(subset=['y']); n+=len(j); ex+=j[['key','date','target','known']].head(2).astype(str).values.tolist()
print('학습에 정답까지 들어간 줄이 표본 밖으로 쌓인 수',n,ex[:12])

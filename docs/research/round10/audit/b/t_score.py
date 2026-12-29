from common import *
h=copy('S'); day=pd.bdate_range('2026-12-29','2027-02-26')
s=pd.read_parquet('s.parquet'); add=[pd.DataFrame({'key':k,'date':day,'x':g.sort_values('date').x.iloc[-1]+0.01}) for k,g in s.groupby('key')]; s2=pd.concat([s,*add])
e=E.Engine(h,at('2027-01-03')); 
part=pd.DataFrame({'series':['pork|all|삼겹살|M'],'day':['2026-12-01'],'value':[20000.],'extra':[np.nan]}); e.store.add('parts',part,'2027-01-03T09:00:00+09:00')   # 끝나지 않은(12/20까지의 주만 넣은) 12월 중간 평균
def sc(d):
    e=E.Engine(h,at(d)); r=L.score_all(e,s2[s2.date<d],Path('/home/user/farmprice/docs/research')); return e,r
for d in ('2027-01-02','2027-01-10','2027-01-11'): 
    e,r=sc(d); print(d,r,{k:v for k,v in pd.Series([(x['round'],x['kind'],x['target_name']) for x in e.scores.rows()]).value_counts().items() if k[0]=='R10'})
print([ (x['series'],x['target_name'],x['basis'],x['actual']) for x in e.scores.rows() if x['kind']=='cut'])
early=[x for x in e.scores.rows() if x['scored_at'][:10]<x['scoreable_from'] or x['scored_at'][:10]<=x['target_end']]; print('공개일/기간 전 채점',len(early))
e.store.add('parts',part.assign(value=21000.),'2027-01-12T09:00:00+09:00'); e,r=sc('2027-02-28'); print('2/28',r)
z=L.latest(e.scores); print('점수 줄에 algorithm_version', 'algorithm_version' in z, '| 구간', any('interval' in c or 'hit' in c for c in z.columns))
t=pd.read_csv(h/'reports/live_summary.csv'); print(t[t.kind=='cut'].to_string()); print(t[(t.kind=='price')&(t['round']=='R10')].to_string()); 
c=z[(z.kind=='cut')]; print(c.groupby('basis').size().to_dict(), 'distinct', c[['series','target_start','target_end']].drop_duplicates().shape[0])
# 1~9차 id 중복
import live9; o=live9.old_records(Path('/home/user/farmprice/docs/research')); print('1~9차',len(o),'id 고유',o.forecast_id.nunique(), 'NaN predicted',o.predicted.isna().sum()); print(z.groupby(['round','future_status']).size().to_dict()); w=pd.read_csv(h/'reports/live_waiting.csv'); print(w.to_string())
print(t.groupby('round').model_version.unique().to_dict())
r9=[json.loads(l) for l in open('/home/user/farmprice/docs/research/round9/live/forecasts.jsonl')]; print(pd.Series([(r.get('model_version'),r.get('model_name')) for r in r9]).value_counts().to_dict(), sorted(r9[0]))

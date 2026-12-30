from t_run1h import *
import model10
h=copy('Y')
f=Fake()
model10.PAR['n_estimators']=30
def widths(h):
    r={(x['series'],x['target_name']):x for x in lat(h)}
    for k in('onion','pork','baechu_winter','tomato'):
        print('  ',k,[(t,r[k,t]['target_start'][:7],r[k,t]['past_mape'],round((r[k,t]['interval']['80'][1]/r[k,t]['interval']['80'][0]-1)*100,1) if 'interval' in r[k,t] else None,r[k,t]['predicted_price']) for t in('m0','m1','m2') if (k,t) in r])
print('12-29 폭'); widths(h)
e,st=go(h,'2026-12-31',f); c=[x for x in e.forecasts.rows() if x['kind']=='cut']; print('기준별',pd.Series([(x['issued_at'][:10],x['basis'],x['observed_at']) for x in c]).value_counts().to_dict()); widths(h)
e.sane=None
E.Engine.sane=lambda *a:[]   # 나무 수를 줄여 학습하므로 검사만 끔(시험용)
e,st=go(h,'2027-01-01',f); print('활성',e.active(),(h/'models/HISTORY.jsonl').read_text()); widths(h); print('1/1 m0',[ (x['data_age_days'],x['future_status'],x['observed_at']) for x in e.forecasts.rows() if x['series']=='onion' and x['target_name']=='m0'])
print('rollback →',E.Engine(h,at('2027-01-02')).rollback()); e,st=go(h,'2027-01-02',f); print('되돌린 다음 실행 뒤 활성',e.active()); print((h/'models/HISTORY.jsonl').read_text())
print('tracks 값 있는 1/2 줄',sum('r9' in x['prices'] for x in e.forecasts.rows() if x['issued_at']>='2027-01-01'))
x=[x for x in e.forecasts.rows() if x['issued_at']>='2027-01-02' and x['series']=='onion']; print([(q['target_name'],q['target_start'],q['target_end'],list(q['prices'])) for q in x])

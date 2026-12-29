from common import *
E.Engine.train=lambda self,*a,**k:None
h=copy('S1')
def show(day):
    r={(x['series'],x['target_name']):x for x in lat(h) if x['kind']=='price'}
    for k in ('onion','pork','baechu_winter','tomato'):
        print('  ',day,k,[(t,r[k,t]['target_start'][:7],r[k,t]['past_mape'],round((r[k,t]['interval']['80'][1]/r[k,t]['interval']['80'][0]-1)*100,1) if 'interval' in r[k,t] else None,r[k,t]['accuracy_note'][-45:]) for t in ('d1','a7','m0','m1','m2','m3','m6','m12') if (k,t) in r])
for d in ('2026-12-31','2027-01-01','2027-01-04','2027-01-05'):
    e,st=go(h,d); print(d,brief(st)); print('일치',match(h,e)); show(d)
    c=[x for x in e.forecasts.rows() if x['kind']=='cut']; print('기준별',pd.Series([(x['issued_at'][:10],x['basis'],x['observed_at'],x['future_status']) for x in c]).value_counts().to_dict())
    o=pd.read_csv(h/'history/oos_live.csv'); print('oos_live',len(o),o.duplicated(['key','date','target']).sum(),o.groupby('date').size().tail(6).to_dict())
print(pd.read_csv(h/'reports/live_summary.csv').head(20).to_string())

from common import *
o=pd.read_csv('H2/history/oos_live.csv'); print(o.head(3).to_string())
L=[json.loads(x) for x in open('H2/ledger/forecasts.jsonl')]
for k in [('cucumber_gasi','m6'),('citrus','m2'),('apple','m6'),('citrus_noji','d30'),('pork','m12'),('onion','d1'),('onion','m1')]:
    r=next(x for x in L if (x['series'],x['target_name'])==k); print({a:r.get(a) for a in('series','target_name','observed_at','data_age_days','data_state','current_price','prices','final_model','interval','p_up','p_down','past_mape','accuracy_note')})
q=pd.read_csv('H2/reports/quality_2026-12-29.csv'); print(q[q.age_days>1].to_string())

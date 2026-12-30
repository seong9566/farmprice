from common import *
import time
def go(h,day,fake=None,hour=9):
    t=time.time(); e=E.Engine(h,at(day,hour)); c=e.run(fake,offline=fake is None,docs=None,tries=2,wait=0); st=json.loads((h/'service/status.json').read_text()); print(f'== {h.name} {day} code {c} {time.time()-t:.0f}s',st['counts'],[x for x in st['steps'] if x['status']!='ok'],flush=True); return e,st
lat=lambda h:json.loads((h/'service/latest.json').read_text())['forecasts']
# A 같은 날 두 번: 다봄 화면이 사이에 들어옴
h=copy('A'); s0=E.Store(h/'store.sqlite'); d=s0.read('parts'); w=d[d.series.str.endswith('|W')&d.series.str.startswith('pork')]; lw=w.day.max(); nx=str((pd.Timestamp(lw)+pd.Timedelta(days=7)).date()); print('마지막 주',lw)
n=w[w.day==lw].assign(day=nx,value=lambda q:q.value*1.10); s0.add('parts',n[['series','day','value','extra']],'2026-12-29T12:00:00+09:00'); 
# 공개 지연 9일 때문에 새 주는 안 쓰일 수 있어 마지막 주 값도 정정
s0.add('parts',w[w.day==lw].assign(value=lambda q:q.value*1.10)[['series','day','value','extra']],'2026-12-29T12:00:00+09:00')
e,st=go(h,'2026-12-29',hour=13); L1={r['forecast_id']:r for r in e.forecasts.rows()}
led={(r['series'],r.get('basis'),r['target_name']):r['prices'].get('serve',r['prices']['final10']) for r in L1.values()}
o=[(r['series'],r['basis'],r['target_name'],led[(r['series'],r['basis'],r['target_name'])],r['predicted_price']) for r in lat(h) if r['series'].startswith('pork_cut') and abs(led[(r['series'],r['basis'],r['target_name'])]/r['predicted_price']-1)>.001]; print('A 서비스≠기록',len(o),o[:3])
# A2 같은 날 두 번: 도매가 하나가 정정됨 → 두 벌
h=copy('A2'); e,st=go(h,'2026-12-29',Fake(f=lambda d:d,first='20261228'),13); r=[x for x in e.forecasts.rows() if x['kind']=='price']; print('A2 양파 d30 줄 수',sum(x['series']=='onion' and x['target_name']=='d30' for x in r), 'price 줄',len(r))
# B 예측 단계만 실패
h=copy('B'); (h/'history/tracks.csv').write_text('issued,series\n2026-12-29,onion\n'); n0=len(lat(h)); e,st=go(h,'2026-12-29'); print('B latest 줄',n0,'→',len(lat(h)),{r['series'].split(':')[0] for r in lat(h)})
# C 기록이 상함
h=copy('C'); p=h/'ledger/forecasts.jsonl'; p.write_text(p.read_text().replace('"onion"','"onionx"',1)); (h/'service/latest.json').write_text('{"forecasts":[]}'); e,st=go(h,'2026-12-29'); print('C 기록 실패인데 서비스 줄',len(lat(h)),'code',st['exit_code'])
# D 과거 날짜로 돌림
h=copy('D'); n0=len(E.Ledger(h/'ledger/forecasts.jsonl','forecast_id').rows()); e,st=go(h,'2026-11-02'); r=e.forecasts.rows()[n0:]; z=[x for x in r if x['series']=='onion' and x['target_name']=='d7'][0]; print('D 덧붙음',len(r),{k:z[k] for k in('issued_at','observed_at','target_end','future_status','model_version')})
e,st=go(h,'2026-12-29',hour=20); print('D 다음 정상 실행 요약\n',pd.read_csv(h/'reports/live_summary.csv').query("model in ('serve','now')").to_string())

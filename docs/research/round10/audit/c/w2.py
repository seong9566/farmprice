import sys; from common import *
# watch: 같은 날 두 벌, past_mape first
import live10
class SC:
    def __init__(s,r): s.r=r
    def rows(s): return s.r
mk=lambda i,day,end,e,b,t='m0':{'forecast_id':i,'round':'R10','future_status':'순수 미래','kind':'price','series':'onion','target_name':t,'target_end':end,'past_mape':b,'ape':{'serve':e},'issued_at':day}
R=[mk('a','2027-01-01','2027-01-31',12,9.41)]+[mk(f'b{i}','2027-0%d-05'%i,'2027-0%d-28'%i,12,2.713) for i in (2,3,4)]
T=pd.Timestamp('2027-05-10'); print('실제 12% 대 기준 2.7%, 첫 줄만 9.41:',live10.watch(Path('H2'),SC(R),T)); print('첫 줄 빼면:',live10.watch(Path('H2'),SC(R[1:]),T))
# tracks에 글자 값
E.Engine.train=lambda self,*a,**k:None
h=copy('T'); p=h/'history/tracks.csv'; d=pd.read_csv(p,dtype=str); d.loc[0,'price']='없음'; d.to_csv(p,index=False)
e,st=go(h,'2026-12-29'); print('tracks 글자',st['exit_code'],[(x['step'],x.get('error')) for x in st['steps'] if x['status']!='ok'],len(e.forecasts.rows()))
# 캐시 바꿔치기·기록 통째 삭제
q=pd.read_parquet(h/'baseline_rows.parquet'); q.loc[q.item_nm=='양파','p']*=2; q.to_parquet(h/'baseline_rows.parquet'); e=E.Engine(h,at('2026-12-29'),True); e.check_baseline(); print('캐시 바꾸면 버리고 다시 만듦',not (h/'baseline_rows.parquet').exists())
for n in('forecasts.jsonl','forecasts.head.json'): (h/'ledger'/n).unlink()
try: e.check_baseline(); print('통째 삭제 못 잡음')
except RuntimeError as x: print('통째 삭제 잡음:',x)
o=pd.read_csv(h/'history/oos_live.csv'); o['lgb']+=1; o.to_csv(h/'history/oos_live.csv',index=False)
(h/'history/SHA256.json').read_text()
try: e.check_baseline()
except RuntimeError as x: print('(기록 삭제로만 멈춤)',x)
# 부분육 화면의 옛 값 2배
k=e.store.read('parts'); m=k.groupby('series').value.apply(lambda s:s.tail(26).median()); r=np.abs(np.log(k.value/k.series.map(m)))>np.log(2); print('저장된 부분육 값 가운데 2배 규칙에 걸릴 과거 값',int(r.sum()),'/',len(k),k[r].series.str.split('|').str[0].value_counts().to_dict(),k[r].day.max())
# 원천 일부: 오류 글의 키(URL 인코딩)
import urllib.parse

from common import *
E.Engine.train=lambda self,*a,**k:None
h=copy('P2'); n=len(E.Engine(h).forecasts.rows()); e=E.Engine(h,at('2027-01-05'),replay=True); c=e.run(offline=True); print('운영 폴더에서 앞선 날짜 되짚기',c,'서비스 발행일',{r['issued_at'][:10] for r in lat(h)},'기록',n,len(e.forecasts.rows()),'서비스에 되짚기 표시',any('replay' in r for r in lat(h)))
E.datetime  # 실제 다음 날(12-30)의 정상 실행 흉내
class D(datetime):
    @classmethod
    def now(c,tz=None): return datetime(2026,12,30,9,tzinfo=tz)
E.datetime=D
try:
    e=E.Engine(h); print('12-30 정상 실행',e.today.date(),e.run(offline=True))
except SystemExit as x: print('12-30 정상 실행 막힘:',x); print('status.json',json.loads((h/'service/status.json').read_text())['run_at'])

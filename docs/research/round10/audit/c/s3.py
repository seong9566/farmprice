from common import *
E.Engine.train=lambda self,*a,**k:None
h=copy('R')
def fac(x,y): return Fake(f=lambda d:d.assign(exmn_dd_avg_prc=[float(v)*(x if (i=='토마토' and t==y) else 1) for v,i,t in zip(d.exmn_dd_avg_prc,d.item_nm,d.exmn_ymd)]))
e,st=go(h,'2026-12-31',fac(1,'20261230')); n0=len(e.forecasts.rows())
e,st=go(h,'2026-12-31',fac(1.05,'20261230')); n1=len(e.forecasts.rows())
e,st=go(h,'2026-12-31',fac(1,'20261230')); n2=len(e.forecasts.rows()); print('A-B-A 기록 증가',n0,n1-n0,n2-n1,match(h,e))
L=e.forecasts.rows(); t=[x for x in L if x['series']=='tomato' and x['target_name']=='d3' and x['issued_at'][:10]=='2026-12-31']; print('기록 순서',[x['prices']['serve'] for x in t],'서비스',[x['predicted_price'] for x in lat(h) if x['series']=='tomato' and x['target_name']=='d3'])
e,st=go(h,'2027-01-08'); z=L10=__import__('live10').latest(e.scores); z=z[(z.series=='tomato')&(z.target_name=='d3')&(z.issued_at.str[:10]=='2026-12-31')]; print('채점 줄',[(a['serve']) for a in z.ape]); 
m=pd.read_csv(h/'reports/live_summary.csv'); print('요약 R10',m[m['round'].str.startswith('R10')&(m.target_name=='d3')&(m.model=='serve')].to_string())
z2=z.assign(day='x').drop_duplicates(['day','series','target_name'],keep='last'); print('요약이 고르는 값',[a['serve'] for a in z2.ape])
print('watch.scored',st['watch'])
# 되짚기가 같은 폴더에 섞이는가
h=copy('P'); e=E.Engine(h,at('2027-02-01'),replay=True); c=e.run(offline=True); print('미래 되짚기',c, {r['issued_at'][:10] for r in lat(h)}); 
try:
    e=E.Engine(h); c=e.run(offline=True); print('오늘 정상 실행',c)
except SystemExit as x: print('오늘 정상 실행 막힘:',x)

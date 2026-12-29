from t_run1h import *
E.Engine.train=lambda self,*a,**k:None
h=copy('E2'); e,st=go(h,'2026-12-31',Fake('empty')); print('E2',st['exit_code'],st['meaning'],{k:v['status'] for k,v in st['sources'].items()})
h=copy('K2'); e=E.Engine(h,at('2027-02-16')); p=e.store.read('parts'); w=p[p.series.str.startswith('pork|')&p.series.str.endswith('|W')]; l=w[w.day==w.day.max()]
for d in pd.date_range('2026-12-21','2027-02-01',freq='7D'): e.store.add('parts',l.assign(day=str(d.date()))[['series','day','value','extra']],'2027-02-16T09:00:00+09:00')
e,st=go(h,'2027-02-16',Fake(f=lambda d:d[d.ctgry_cd!='200'])); print('K2',st['exit_code'],st['meaning'],{k:v for k,v in st['skipped'].items() if k in('onion','clove')},{k:v['status'] for k,v in st['sources'].items()})

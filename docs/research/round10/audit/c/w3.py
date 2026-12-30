from common import *
import model10
model10.PAR['n_estimators']=10
h=copy('J'); a0=E.Engine(h).active(); sh={p.name:E.sha(p) for p in (h/'models'/a0).iterdir()}
real=E.Engine.sane; E.Engine.sane=lambda *a:['시험 거절']
for i in (1,2):
    try: E.Engine(h,at('2026-12-31'),True).train(targets=('d1',))
    except Exception as x: print('거절',i,type(x).__name__,str(x)[:160])
print('쓰던 묶음 그대로',E.Engine(h).active()==a0 and sh=={p.name:E.sha(p) for p in (h/'models'/a0).iterdir()},[p.name for p in (h/'models').iterdir()])
E.Engine.sane=lambda *a:[]
v=E.Engine(h,at('2027-01-01'),True).train(targets=('d1',)); print('새 묶음',v); e=E.Engine(h,at('2027-01-02'),True); print('되돌리기1',e.rollback(),'올해 학습함',e.trained_this_year()); print('되돌리기2(한 번 더)',e.rollback())

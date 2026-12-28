import sys,json,shutil,collections; sys.path[:0]=['/home/user/farmprice/scripts/research/r9','/home/user/farmprice/scripts/research/r8']
from pathlib import Path
import pandas as pd, live9 as L
src=Path('/home/user/farmprice/docs/research/round9/live/forecasts.jsonl'); rows=[json.loads(x) for x in src.open()]
L.verify(rows); print('chain ok',len(rows))
def t(n,f):
    r=[dict(x) for x in rows]; f(r)
    try: L.verify(r); print(n,'NOT DETECTED')
    except SystemExit as e: print(n,'detected')
def a(r): r[100]['predicted_price']+=1
def b(r): del r[200]
def c(r): del r[-5:]
def d(r):
    r[100]['predicted_price']+=1; p=r[99]['row_hash']
    for i in range(100,len(r)): r[i]['prev_hash']=p; p=r[i]['row_hash']=L.digest(r[i])
t('edit',a);t('delete middle',b);t('truncate tail',c);t('rewrite whole chain',d)
f=pd.DataFrame(rows); print(f.groupby(['target_name','target_start','target_end','future_status','data_age_days']).size().to_string()); print(f.issued_at.unique()[:3],f.observed_at.value_counts().to_dict(),f.beyond_30d.sum(),f.backtest_mape_pct.isna().sum(),f.forecast_id.duplicated().sum(),f.model_version.unique())
import hashlib; print(hashlib.sha256(Path(L.__file__).with_name('model9.py').read_bytes()).hexdigest()[:12])
o=L.old_records(Path('/home/user/farmprice/docs/research')); today=pd.Timestamp('2026-12-28'); print(o.groupby(['round','status']).agg(n=('end','size'),first_end=('end','min')).to_string())
s=pd.read_parquet('r8/series8.parquet'); last=s.groupby('key').date.max(); o['last']=o.key.map(last); e=pd.to_datetime(o.end); print('target end <= last obs:',((e<=o['last'])).groupby([o['round'],o.status]).sum().to_string())
sc,tot,bad=L.score(s,Path('/home/user/farmprice/docs/research')); print(tot.to_string())
g=f[(f.series=='onion')]; print(g[['target_name','current_price','predicted_price','backtest_mape_pct']].to_string())

from common import *
# 5배 규칙으로 실제 급등이 빠질 때 지수가 어떻게 되나: 애호박 2020-08, 시금치 2022
raw=pd.read_parquet('H0/baseline_rows.parquet'); 
for it,vr,a,b in (('호박','애호박','2020-08-05','2020-08-20'),('시금치','시금치','2022-08-25','2022-09-15'),('상추','청','2022-06-28','2022-07-20')):
    q=raw[(raw.item_nm==it)&(raw.vrty_nm==vr)&(raw.grd_nm=='상품')].sort_values('date'); q=q.assign(ref=q.groupby(['sgg_cd','unit','unit_sz']).p.transform(lambda v:v.rolling(60,min_periods=20).median().shift(1))); q['held']=np.log(q.p/q.ref).abs()>np.log(5)
    z=q[(q.date>=a)&(q.date<=b)]; print(it,vr); print(z.groupby('date').agg(mean=('p','mean'),ref=('ref','mean'),held=('held','sum'),cities=('p','size'),mean_kept=('p',lambda v:v[~q.loc[v.index,'held']].mean())).round(0).query('held>0').to_string())
s=pd.read_parquet('s.parquet')
for k in ('onion','apple','pear','aehobak','cucumber_dadagi'):
    x=s[(s.key==k)&(s.date>='2021-10-01')].set_index('date').x.sort_index(); st=x.diff().abs(); u=st.rolling(250,min_periods=60).median()+1e-4; j=st>np.maximum(12*u,.35); print(k,[(str(d.date()),round(float(np.exp(x[:d].iloc[-2]))),round(float(np.exp(x[d]))),round(float(np.exp(x[d:].iloc[min(3,len(x[d:])-1)])))) for d in x.index[j] if d>=pd.Timestamp('2022-01-01')])

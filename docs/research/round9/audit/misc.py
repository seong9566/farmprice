import pandas as pd, numpy as np
h=pd.read_csv('r9/head_pool.csv'); print(h[h.holm_p<.2][['key','target','view','best','best_mape','r9_mape','p','holm_p']])
m=pd.read_csv('r9/head_pool_methods.csv'); ps=pd.read_csv('r8/pool_scores.csv'); ps=ps[ps.period=='head']
j=m[m.method.isin(['g8','g8s','lgbm','ridge','now','normal','season_full'])].merge(ps[['key','target','view','method','mape','n']],on=['key','target','view','method']); d=(j.mape_x-j.mape_y).abs(); print('R8 carry-over cells',len(j),'diff>0.01:',(d>.01).sum(),'max',d.max()); print(j[d>.01].head(8).to_string())
old=pd.read_csv('r8/old_table.csv'); o=pd.read_csv('r9/head_old_methods.csv'); w=o[o.method.isin(['prior','g8','g8b'])].merge(old.melt(id_vars=['item','target','view'],value_vars=['prior','g8','g8b'],var_name='method',value_name='v'),on=['item','target','view','method']); d=(w.mape-w.v).abs(); print('old carry',len(w),'max',d.max())
s=pd.read_parquet('r8/series8.parquet').pivot(index='date',columns='key',values='x')
for a,b in (('cherry','cherry_daechu'),('cherry','cherry_old'),('apple','apple_rep'),('pear','pear_rep'),('grape','grape_shine'),('onion','onion_new'),('citrus','citrus_siseol')):
    q=s[[a,b]].loc['2022':].dropna(how='all'); z=q.dropna(); print(a,b,'days',len(q),'both',len(z),'same%',round(((z[a]-z[b]).abs()<1e-9).mean()*100,1))
c=h[(h.decision=='CONFIRMED')&h['view'].isin(['all','d23'])]; print('confirmed cherry/cherry_daechu both:',len(set(c[c.key=='cherry'].target)&set(c[c.key=='cherry_daechu'].target)))
print(c[c.target.isin(['M2','M12','M3','M6'])][['key','target','view','best','best_mape','r9_mape','p']].to_string())
e=pd.read_csv('r9/econ9.csv'); a=e[e.user=='농가'].reset_index(drop=True); b=e[e.user=='유통업체'].reset_index(drop=True); num=a.select_dtypes('number').columns; print('farm rows',len(a),'identical to distributor',np.allclose(a[num],b[num],equal_nan=True)); x=e[e.cost_level=='보통']; x=x.assign(win=x.forecast_ci_low>0,lose=x.forecast_ci_high<0); print(x.groupby('user')[['win','lose']].agg(['sum','size']))
# econ missing ma30 rule in hold
p=pd.read_parquet('r9/pred9.parquet',columns=['key','date','target','y','r9','ma30','season_full']); p=p[(p.target=='d30')&(p.date>='2022-01-01')&(p.date<='2026-11-30')].dropna(subset=['y','r9']); r=[]
for k in b.key.unique():
    g=p[p.key==k]; gain=(np.expm1(g.y)-.025)*100; t=b[(b.key==k)&(b.cost_level=='보통')].iloc[0]; ma=((g.ma30>.025)*gain).mean(); f=((np.expm1(g.r9)>.025)*gain).mean(); r.append((k,t.forecast_pct,round(f,3),t.best_plain,t.plain_pct,round(ma,3)))
print(pd.DataFrame(r,columns=['key','stored_fc','mine_fc','best_plain','plain','avg_rule']).to_string())
k=pd.read_csv('r9/krei9.csv'); q=k[(k['item'].isin(['daepa','baechu']))&k.k.eq(0)&k.ship.notna()&(k.goal>='2019')]; print(q[['item','issue','ship','ship_text']].iloc[::9].to_string())

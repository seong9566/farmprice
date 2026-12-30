# 엔진 predict/rows 없이: 모델 joblib + frame + choice10/keep10로 모든 도매·경락 값 재계산
import json, joblib, sys, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')
from pathlib import Path
import model10 as M
H=Path('H2'); R=Path('/home/user/farmprice/scripts/research/r10')
full=pd.read_parquet('full.parquet'); ch=pd.read_csv(R/'choice10.csv'); kp=pd.read_csv(R/'keep10.csv').set_index(['key','target_name']).serve.to_dict()
pool=ch[ch.space=='pool'].set_index(['key','target']).final.to_dict(); old=ch[ch.space=='old'].set_index(['key','target']).final.to_dict()
NM={"d1":"D1","d3":"D3","d7":"D7","d14":"D14","d30":"D30","a7":"A7","a30":"A30","m0":"CM","m1":"NM","m2":"M2","m3":"M3","m6":"M6","m12":"M12"}
SI=["now","ma7","ma30","normal","last_year","season_half","season_full"]; EX=["lgb","lgbr","rid","krid"]; T=pd.Timestamp('2026-12-29')
ver=(H/'models/ACTIVE').read_text().strip(); oos=pd.read_parquet(H/'history/oos.parquet'); V={}
for t in M.TARGETS:
    q=M.table(full,t); tl=q[q.date==q.groupby('key').date.transform('max')].reset_index(drop=True)
    p=joblib.load(H/f'models/{ver}/{t}.joblib').predict(tl); c=p[EX].mean(axis=1); g=c.where(p.grp.isna(),(c+p.grp)/2); pp=c.copy()
    if t in('m2','m3','m6','m12'):
        h=oos[oos.target==t][['key','date',*EX]].merge(q,on=['key','date']); h=h[(h.known<'2026-01-01')&(h.date>='2021-01-01')&h.y.notna()]
        z=h[[*SI,*EX]].assign(now=0.0,c10=h[EX].mean(axis=1)); er=(np.exp(z.sub(h.y,axis=0))-1).abs().groupby(h.key).mean(); w=np.exp(-8*np.log(er.div(er.c10,axis=0)))
        zz=pd.concat([tl[[c0 for c0 in SI]],p[EX]],axis=1).assign(now=0.0,c10=c)
        for i,k in tl.key.items():
            if k in w.index:
                a=zz.loc[i]; b=w.loc[k][a.index].where(a.notna()&w.loc[k][a.index].notna(),0); pp[i]=(c[i]+(b*a.fillna(0)).sum()/b.sum())/2
    for i,r in tl.iterrows():
        f=pool.get((r.key,NM.get(t,'')),'g10' if r.key in('beef','pork') else 'c10'); V[r.key,t]=dict(c10=c[i],g10=g[i],p10=pp[i],season_half=r.season_half,now=0.,x0=r.now,date=r.date); V[r.key,t]['f']=V[r.key,t][f]
ops={}
for fo,mp in (('crops',{'onion':'onion','garlic':'clove'}),('fruit',{'apple':'apple','pear':'pear'}),('livestock',{'beef':'beef','pork':'pork'})):
    d=pd.read_csv(f'/home/user/farmprice/web/data/{fo}/forecast.csv'); d=d[d['item'].isin(mp)]; d=d[d.market.fillna('wholesale')=='wholesale'] if 'market' in d else d
    ops|={(mp[r['item']],r['month']):float(r['mid']) for _,r in d.iterrows()}
G=[('d1',1),('d3',3),('d7',7),('d14',14),('d30',30),('d37',37),('d45',45)]; rows=[]
for l in (H/'ledger/forecasts.jsonl').open():
    r=json.loads(l)
    if r['kind']!='price': continue
    k,t=r['series'],r['target_name']; v=V[k,t]; gap=(T-v['date']).days; ln=lambda h,m='f':np.interp(h,[0]+[b for _,b in G],[0]+[V[k,a][m] for a,_ in G])
    if t[0]=='d': y={m:ln(int(t[1:])+gap,m) for m in('f','g10','c10')}
    elif t[0]=='a': n=int(t[1:]); y={m:v[m]+np.log(np.mean([np.exp(ln(j+gap,m)) for j in range(1,n+1)]))-np.log(np.mean([np.exp(ln(j,m)) for j in range(1,n+1)])) for m in('f','g10','c10')}
    else: y={m:v[m] for m in('f','g10','c10')}
    fin=np.exp(v['x0']+y['f'])
    if t in('m1','m3','m6') and (k,'2026-12') in ops:
        gm=str(T.to_period('M')+int(t[1:])); base=ops[k,gm]; last=base*np.exp(.5*(v['x0']-np.log(ops[k,'2026-12']))); mine=np.exp(v['x0']+(y['g10'])); u=old.get((k,NM[t]),'o10')
        same=int(gm[5:]) not in {'apple':(8,9,10),'pear':(8,)}.get(k,()); fin={'last':last,'o10':np.sqrt(mine*last),'base':base,'c10':np.exp(v['x0']+y['c10']),'p10':np.exp(v['x0']+v['p10'])}[u] if same else last
        fin={'ops':base,'now':np.exp(v['x0'])}.get(kp.get((k,t)),fin)
    elif kp.get((k,t))=='now': fin=np.exp(v['x0'])
    rows.append((k,t,r['prices']['serve'],fin,abs(fin/r['prices']['serve']-1)*100,r['final_model']))
d=pd.DataFrame(rows,columns=['key','t','serve','mine','diff','used']); print(len(d),'차이>0.05%',(d['diff']>.05).sum(),d.sort_values('diff').tail(8).to_string()); print(d.groupby('t')['diff'].max())

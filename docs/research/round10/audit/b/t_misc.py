from common import *
import multiprocessing as mp, time, sqlite3
# 1. 급등: 과거 자료에서 '이상값 확인'에 걸렸을 날 / 5배 걸러냄
s=pd.read_parquet('s.parquet'); s=s[s.date>='2021-10-01']; out=[]
for k,g in s.groupby('key'):
    x=g.set_index('date').x.sort_index(); st=x.diff().abs(); u=st.rolling(250,min_periods=60).median()+1e-4; r=st.rolling(3).max(); b=(r>np.maximum(12*u,.35))&(x.index>='2022-01-01')
    # 급등 뒤 7일 안에 원래 자리(±절반)로 돌아왔는지
    j=st>np.maximum(12*u,.35); ev=[d for d in x.index[j] if d>=pd.Timestamp('2022-01-01')]
    real=sum(1 for d in ev if len(x[d:][1:4]) and abs(x[d:][1:4].median()-x[:d].iloc[-2])>.5*abs(x[d]-x[:d].iloc[-2]))
    out.append((k,int(b.sum()),len(ev),real))
o=pd.DataFrame(out,columns=['key','말하지 않은 조사일','급변','그 뒤 3번 조사에서도 유지']); print(o[o.iloc[:,1]>0].to_string()); print(o.iloc[:,1:].sum().to_dict())
raw=pd.read_parquet('H0/baseline_rows.parquet'); raw=raw[(raw.date>='2019-01-01')]
t=raw.sort_values('date').assign(sr=lambda d:d.sgg_cd+'|'+d.item_nm+'|'+d.vrty_nm+'|'+d.grd_nm+'|'+d.unit.fillna('')+d.unit_sz.astype(str)); t=t[t.item_nm.isin({v[0] for v in __import__('series8').S.values()})]
t['ref']=t.groupby('sr').p.transform(lambda v:v.rolling(60,min_periods=20).median().shift(1)); q=t[t.ref.notna()&(t.date>='2020-01-01')]; b=(np.log(q.p/q.ref).abs()>np.log(5)); print('5배 규칙에 걸리는 과거 줄',int(b.sum()),'/',len(q)); print(q[b].groupby(['item_nm','vrty_nm']).agg(n=('p','size'),days=('date','nunique'),a=('date','min'),z=('date','max')).to_string())
# 2. 주 이름표 풀이 2020~2032 전수
bad=[]
for d in pd.date_range('2020-01-06','2032-12-27',freq='W-MON'):
    z=d+pd.Timedelta(days=6); 
    for yy in {(d+pd.Timedelta(days=3)).year,d.year,z.year}:
        g=P.week_start(f'{yy%100:02d}년 01주 ({d.month}/{d.day} ~ {z.month}/{z.day})')
        if g!=d.date(): bad.append((str(d.date()),yy,str(g)))
print('주 이름표 틀림',bad[:5],len(bad))
# 3. 기록 파일
r=Path('t/led'); shutil.rmtree(r,ignore_errors=True); r.mkdir(parents=True); l=S0.Ledger(r/'f.jsonl','id'); l.append([{'id':str(i)} for i in range(3)]); (r/'f.jsonl').unlink(); (r/'f.head.json').unlink(); print('둘 다 지움 → rows',S0.Ledger(r/'f.jsonl','id').rows())
l.append([{'id':'a','v':1},{'id':'b','v':2}]); rs=l.rows(); prev=''; rs[0]['v']=999
with (r/'f.jsonl').open('w') as h:
    for x in rs: x['prev_hash']=prev; x['row_hash']=prev=S0.digest(x); h.write(json.dumps(x)+'\n')
(r/'f.head.json').write_text(json.dumps({'rows':2,'last_hash':prev})); print('해시까지 다시 쓰면',S0.Ledger(r/'f.jsonl','id').rows()[0]['v'])
# 4. sqlite REPLACE
st=S0.Store(r/'s.sqlite'); st.add('k',pd.DataFrame({'series':['a'],'day':['2026-01-01'],'value':[10.],'extra':[np.nan]}),'t'); st.db.execute("insert or replace into obs(id,source,series,day,value,extra,seen_at) values(1,'k','a','2026-01-01',99,null,'t')"); st.db.commit(); print('REPLACE 뒤',st.read('k').value.tolist(), st.db.execute('select count(*) from obs').fetchone())
# 5. 동시에 덧붙이기
def app(i): S0.Ledger(r/'c.jsonl','id').append([{'id':f'{i}-{j}','t':'x'*200} for j in range(700)])
S0.Ledger(r/'c.jsonl','id').append([{'id':f'z{j}'} for j in range(1500)])
ps=[mp.Process(target=app,args=(i,)) for i in range(2)]; [p.start() for p in ps]; [p.join() for p in ps]
try: print(len(S0.Ledger(r/'c.jsonl','id').rows()))
except Exception as x: print('동시 덧붙임 뒤:',x)
# 6. 잠금
h=copy('lock'); (h/'run.lock').write_text('')
try: E.Engine(h,at('2026-12-29')).run(offline=True)
except BaseException as x: print('빈 run.lock:',type(x).__name__,x)
(h/'run.lock').write_text(json.dumps({'pid':1,'at':'2020'}))
try: E.Engine(h,at('2026-12-29')).run(offline=True)
except BaseException as x: print('죽은 실행의 pid를 다른 프로그램이 물려받음:',type(x).__name__,x)
real=Path.exists; Path.exists=lambda p,**k: False if str(p).startswith('/proc/') else real(p,**k)
E.Engine._run=lambda self,*a:'돌았음'; print('/proc 없는 맥, 살아 있는 pid 1 잠금:',E.Engine(h,at('2026-12-29')).run(offline=True)); Path.exists=real
# 7. 캐시 변조
h=copy('cache'); c=pd.read_parquet(h/'baseline_rows.parquet'); c.loc[c.item_nm=='양파','p']*=2; c.to_parquet(h/'baseline_rows.parquet'); e=E.Engine(h,at('2026-12-29')); e.check_baseline(); e.load_models(); s2,_=e.series(); print('캐시 양파 2배: verify 통과, 양파 지금값',round(float(np.exp(s2[s2.key=='onion'].x.iloc[-1]))))

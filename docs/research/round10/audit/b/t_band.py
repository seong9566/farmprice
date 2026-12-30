# 과거 표본 밖 예측(oos)이 늘어나지 않으면 범위가 어떻게 되나: 자료를 날짜만 밀어 뒤 해를 흉내
from common import *
import risk10 as R
full=pd.read_parquet('full.parquet'); e=E.Engine(Path('H0'),at('2026-12-29')); oos=e.history_oos(); print('oos 끝',oos.date.max(), '정답 있는 끝 d30'); 
for t in ('d7','m1'):
    q=E.M.table(full,t); h=oos[oos.target==t][['key','date',*E.M.EXPERTS]].merge(q,on=['key','date']); h['c10']=h[list(E.M.EXPERTS)].mean(axis=1)
    lastq=q[q.date>=q.date.max()-pd.Timedelta(days=500)]
    for yr in (0,1,2,3,4,5):
        g=E.Engine(Path('H0'),at(f'{2026+yr}-12-29')); extra=[lastq.assign(date=lastq.date+pd.Timedelta(days=364*k)) for k in range(1,yr+1)]; qq=pd.concat([q,*extra]).drop_duplicates(['key','date'],keep='last'); hh=h[h.known<g.today]
        try: b=g.bands(qq,hh,t); print(t,g.today.date(),'범위 있는 줄',int(b.lo80.notna().sum()),'onion 80%',[round(float(v),3) for v in b.loc['onion',['lo80','hi80']]] if 'onion' in b.index else None)
        except Exception as x: print(t,g.today.date(),type(x).__name__,x)
# 라벨과 값 불일치
L0=[json.loads(l) for l in open('H0/ledger/forecasts.jsonl')]; P0=[r for r in L0 if r['kind']=='price']; mis=[(r['series'],r['target_name'],r['final_model'],r['prices'].get(r['final_model']),r['prices']['serve']) for r in P0 if r['final_model'] in r['prices'] and abs(r['prices'][r['final_model']]-r['prices']['serve'])>.11]; print('이름표≠값',mis); print('final_model 값이 prices에 없음',sum(r['final_model'] not in r['prices'] for r in P0))
print('운영 예측 버전 칸', [k for k in P0[0] if 'ops' in k]); print('비밀키 흔적', os.popen("grep -rl 'SECRETKEY123' t H0 2>/dev/null | head").read())

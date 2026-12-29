from common import *
h=Path('t/inbox'); shutil.rmtree(h,ignore_errors=True); h.mkdir(parents=True)
def page(rows,head=('구분','삼겹살','안심','목심')): return '<table>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in r)+'</tr>' for r in [head,*rows])+'</table>'
def show(n): 
    try: d,b=X.parts(h); print(n,d[['series','day','value']].values.tolist()[:4],b)
    except Exception as e: print(n,'예외',type(e).__name__,e)
    [f.unlink() for f in h.glob('*')]
real=pd.Timestamp.now
class T(pd.Timestamp): pass
import unittest.mock as um
with um.patch.object(X.pd,'Timestamp',wraps=pd.Timestamp) as t:
    t.now=lambda tz=None: pd.Timestamp('2027-01-03 09:00',tz=tz)
    (h/'a.html').write_text(page([('26년 12월','25,000','12,000','16,000'),('26년 52주 (12/21 ~ 12/27)','25,000','12,000','16,000')])); show('1월 3일에 저장한 화면의 12월 중간 평균:')
(h/'a.html').write_text(page([('2026년 50주 (12/7 ~ 12/13)','25,000','12,000','16,000')])); show('이름표 형식 변경(26년→2026년):')
(h/'a.html').write_text(page([('26년 50주 (12/7 ~ 12/13)','250,000','1','16,000')])); show('10배·1원:')
(h/'a.html').write_text(page([('26년 50주 (12/7 ~ 12/13)','25,000.5','-','16,000원')])); show('소수점·원 표기:')
(h/'a.html').write_text(page([('26년 50주 (12/7 ~ 12/13)','25,000','12,000','16,000')])); (h/'b.html').write_text(page([('26년 13월','1','1','1')])); show('한 파일에 13월:')
(h/'z_old.html').write_text(page([('26년 50주 (12/7 ~ 12/13)','25,000','12,000','16,000')])); (h/'a_new.html').write_text(page([('26년 50주 (12/7 ~ 12/13)','26,000','12,000','16,000')])); os.utime(h/'z_old.html',(1,1)); show('옛 화면 z_old=25,000, 새 화면 a_new=26,000:')
(h/'a.html').write_bytes(page([('26년 50주 (12/7 ~ 12/13)','25,000','12,000','16,000')]).encode('euc-kr')); show('EUC-KR 저장:')
(h/'a.html').write_text(page([('26년 50주 (12/7 ~ 12/13)','25,000','12,000','16,000')])[:60]); show('잘린 파일:')
(h/'a.htm').write_text(page([('26년 50주 (12/7 ~ 12/13)','25,000','12,000','16,000')])); show('확장자 .htm:')
# 윤년·2월·공휴일
print('2028-02-29에서 d30',(pd.Timestamp('2028-01-30')+pd.Timedelta(days=30)).date(), 'm1 of 2028-01-31', (pd.Period('2028-01')+1).end_time.date())
x=pd.Series(1.,pd.DatetimeIndex([d for d in pd.bdate_range('2027-01-04','2027-02-26') if not pd.Timestamp('2027-02-06')<=d<=pd.Timestamp('2027-02-09')])); print('설 2027-02-06 목표:',L.actual(x,pd.Timestamp('2027-02-06'),pd.Timestamp('2027-02-06')))
# 부분육 채점 정답이 중간 평균인지 + 요약 묶음
z=[json.loads(l) for l in open('H0/ledger/forecasts.jsonl')]; c=[r for r in z if r['kind']=='cut']; print(pd.Series([(r['basis'],r['target_name'],r['future_status'],r['scoreable_from']) for r in c]).value_counts().to_string())
db=S0.Store(copy('rep')/'store.sqlite').db; db.execute("insert or replace into obs select id,source,series,day,value*2,extra,seen_at from obs where id=1"); db.commit(); print('REPLACE 값',db.execute('select value from obs where id=1').fetchone(), 'verify 는 obs를 보지 않음')

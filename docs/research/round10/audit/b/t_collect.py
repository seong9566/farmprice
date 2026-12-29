from common import *
print(last.columns.tolist(), last.exmn_ymd.max(), len(last), last.groupby(['sgg_cd']).size().to_dict())
def run(name,fake,day='2027-01-04',h=None):
    h=h or copy('c'); e=E.Engine(h,at(day)); r=e.collect(fake,2,0); print(name,json.dumps({k:{a:b for a,b in v.items() if a not in('from','to')} for k,v in r.items()},ensure_ascii=False)); return e,r
run('정상',Fake())
run('빈응답',Fake('empty'))
run('쉼표 숫자',Fake(f=lambda d:d.assign(exmn_dd_avg_prc=d.exmn_dd_avg_prc.astype(float).map('{:,.0f}'.format))))
run('totalCount 없음(3주 끊긴 뒤)',Fake('nototal'),'2027-01-25'); run('  같은 조건 정상',Fake(),'2027-01-25')
run('경락가 금액 칸 이름 바뀜',Fake('amtname')); run('경락가 등급 이름 바뀜',Fake('gradename'))
run('품목 이름 바뀜(양파→양파(국산))',Fake(f=lambda d:d.assign(item_nm=d.item_nm.replace('양파','양파(국산)'))))
run('한 도시 빠짐 전체 정상 응답',Fake(f=lambda d:d[d.sgg_cd!='1101']))
# 부류 400만 3주 빈 응답 → 복구
h=copy('gap'); 
for day,f in (('2027-01-04',Fake()),('2027-01-29',Fake(f=lambda d:d[(d.ctgry_cd!='400')|(d.exmn_ymd<'20270105')])),('2027-02-01',Fake())):
    e,_=run('부류400 '+day,f,day,h)
o=e.store.read('kamis'); o['fruit']=o.series.str.contains(r'\|사과\|후지'); o=o[o.day>'2026-12-28']
print('사과 후지 조사일', o[o.fruit].day.unique().tolist()); print('양파 조사일 수', o[o.series.str.contains(r'\|양파\|')].day.nunique())

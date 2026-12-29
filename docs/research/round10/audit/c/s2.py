from common import *
E.Engine.train=lambda self,*a,**k:None
h=copy('E'); e,st=go(h,'2026-12-31',Fake('empty')); print('빈 응답',brief(st),match(h,e))
# 형식 변화: 수집만
for n,f in (('쉼표',Fake(f=lambda d:d.assign(exmn_dd_avg_prc=d.exmn_dd_avg_prc.map(lambda v:f'{float(v):,.0f}')))),('금액칸',Fake('amtname')),('등급이름',Fake('gradename')),('양파이름',Fake(f=lambda d:d.assign(item_nm=d.item_nm.replace('양파','양파(국산)')))),('total없음',Fake('nototal')),('일부도시0',Fake(f=lambda d:d[d.sgg_cd!='2100'])),('얼음(새 날 없음)',Fake(first='20270101'))):
    p=copy('C'); en=E.Engine(p,at('2026-12-31'),replay=True); print(n,en.collect(f,2,0.0))
# 멈춘 원천: 응답은 오지만 새 날이 없다(12-31까지 받은 뒤)
class Frozen(Fake):
    def get(s,url,params=None,timeout=0):
        if 'perRegion' in url:
            params={**params,'cond[exmn_ymd::LTE]':min(params['cond[exmn_ymd::LTE]'],'20261230')}
        elif params['startYmd']>'20261230': params={**params,'startYmd':'20270102'}
        return super().get(url,params,timeout)
h=copy('F'); go(h,'2026-12-31')
for d in ('2027-01-08','2027-01-13'):
    e,st=go(h,d,Frozen()); print('얼어붙은 원천',d,brief(st)[:3],pd.read_csv(h/f'reports/quality_{d}.csv').set_index('key').state[['onion','apple','pork']].to_dict())
# 과일 부류만 끊김
nof=lambda d:d[d.ctgry_cd!='400']
h=copy('A'); go(h,'2026-12-31')
for d in ('2027-01-12','2027-01-20','2027-02-16'):
    e,st=go(h,d,Fake(f=nof) if 0 else type('N',(Fake,),{'get':lambda s,u,params=None,timeout=0: Fake.get(s,u,{**params,'cond[exmn_ymd::LTE]':min(params['cond[exmn_ymd::LTE]'],'20261230')} if 'perRegion' in u and params['cond[ctgry_cd::EQ]']=='400' else params,timeout)})()); q=pd.read_csv(h/f'reports/quality_{d}.csv').set_index('key').state
    print('과일 끊김',d,brief(st)[:3],{k:v for k,v in q.items() if k in('onion','apple','pear')},{k:v for k,v in st['skipped'].items() if k in('apple','pear')})

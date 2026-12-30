from t_run1h import *
import model10
# J 같은 날 재학습 실패가 쓰던 묶음을 덮는가
h=copy('J'); e=E.Engine(h,at('2026-12-29')); v=e.active(); b=E.sha(h/f'models/{v}/d1.joblib'); keep=dict(model10.PAR); model10.PAR['n_estimators']=5; real=E.Engine.sane; E.Engine.sane=lambda *a:['d1: 시험용 불합격']
try: e.train(targets=('d1',),threads=1)
except RuntimeError as x: print('J 학습 거부:',str(x)[:90])
print('J 활성 그대로',e.active()==v,'| 쓰던 d1 파일 바뀜',E.sha(h/f'models/{v}/d1.joblib')!=b); e.load_models(); print('J load_models 통과, manifest targets',list(json.loads((h/f'models/{v}/manifest.json').read_text())['targets']))
E.Engine.sane=real; model10.PAR.update(keep)
E.Engine.train=lambda self,*a,**k:None
# E 빈 응답이 '정상'으로 열흘
h=copy('E'); e,st=go(h,'2027-01-08',Fake('empty')); print('E',st['meaning'],{k:v['status'] for k,v in st['sources'].items()}, pd.read_csv(h/'reports/quality_2027-01-08.csv').set_index('key').loc[['onion','pork'],['age_days','state']].to_dict())
x=[r for r in lat(h) if r['series']=='onion']; print('E 양파',[(r['target_name'],r['data_age_days'],r['past_mape']) for r in x][:7])
# K 양파 50일 끊김
h=copy('K'); e,st=go(h,'2027-02-16',Fake(f=lambda d:d[d.ctgry_cd!='200'])); q=pd.read_csv(h/'reports/quality_2027-02-16.csv').set_index('key'); print('K',st['exit_code'],st['meaning'],q.loc[['onion','clove','baechu'],['age_days','state']].to_dict(),'양파 줄',sum(r['series']=='onion' for r in lat(h)))
# L 23일 기준 두 번
h=copy('L'); 
E.Engine.train=lambda self,*a,**k:None
f=Fake(first='20261229'); f.stop='20270121'
g=f.get
def lag(url,params=None,timeout=0):
    if 'perRegion' not in url and params['startYmd']>f.stop: return Resp(t='<response><header><resultCode>00</resultCode></header><body><items/></body></response>')
    return g(url,params,timeout)
f.get=lag
go(h,'2027-01-25',f); f.stop='20270125'; e,st=go(h,'2027-01-26',f); print('L 1월 23일 기준',pd.Series([(x['basis'],x['issued_at'][:10],x['observed_at']) for x in e.forecasts.rows() if x['kind']=='cut' and x['basis']=='23일 기준' and x['issued_at']>'2027']).value_counts().to_dict())
h=copy('A3'); e,st=go(h,'2026-12-29',Fake(f=lambda d:d.assign(exmn_dd_avg_prc=np.where(d.item_nm=='양파',(d.exmn_dd_avg_prc.astype(float)*1.01).round(),d.exmn_dd_avg_prc)),first='20261228'),13); r=[x for x in e.forecasts.rows() if x['kind']=='price']; print('A3 양파 d30 줄',[(x['issued_at'],x['prices']['serve'],x['forecast_id'][-7:]) for x in r if x['series']=='onion' and x['target_name']=='d30'],'토마토 d30 줄',sum(x['series']=='tomato' and x['target_name']=='d30' for x in r),'price 줄',len(r))

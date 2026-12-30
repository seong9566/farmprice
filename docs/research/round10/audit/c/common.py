import sys, os, json, shutil; sys.path.insert(0,'/home/user/farmprice/scripts/research/r10')
os.environ['DATA_GO_KR_SERVICE_KEY']='SECRETKEY123'
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, engine10 as E, sources10 as X, live10 as L, store10 as S0, parts10 as P
from pathlib import Path
from datetime import datetime
at=lambda d,h=9: datetime.fromisoformat(d).replace(hour=h,tzinfo=E.KST)
def copy(n):
    p=Path('/home/user/audit_c/t')/n; shutil.rmtree(p,ignore_errors=True); shutil.copytree('/home/user/audit_c/H2',p); return p
last=pd.concat([pd.read_csv(f,dtype=str).assign(ctgry_cd=f.name[5:8]) for f in Path('/home/user/audit_c/H2/baseline/kamis').glob('2026_*.csv.gz')])
last=last[last.exmn_ymd==last.exmn_ymd.max()]
class Resp:
    status_code=200
    def __init__(s,j=None,t=''): s.j,s.text=j,t
    def json(s): return s.j
class Fake:
    """마지막 조사일 값을 평일마다 되풀이하는 aT, 고정값 경락가. mode로 비튼다"""
    def __init__(s,mode='ok',f=lambda d:d,first='20261229'): s.mode,s.f,s.first,s.n=mode,f,first,0
    def get(s,url,params=None,timeout=0):
        s.n+=1; m=s.mode
        if 'perRegion' in url:
            if m=='empty' : return Resp({'response':{'header':{'resultCode':'00'},'body':{'totalCount':0,'items':''}}})
            a,b=max(params['cond[exmn_ymd::GTE]'],s.first),params['cond[exmn_ymd::LTE]']
            d=last[(last.sgg_cd==params['cond[sgg_cd::EQ]'])&(last.ctgry_cd==params['cond[ctgry_cd::EQ]'])] if 'ctgry_cd' in last else last[last.sgg_cd==params['cond[sgg_cd::EQ]']]
            q=[d.assign(exmn_ymd=t.strftime('%Y%m%d')) for t in pd.bdate_range(a,b)] if a<=b else []
            d=s.f(pd.concat(q)) if q else last.iloc[:0]
            tot=len(d); n=int(params['numOfRows']); d=d.iloc[(params['pageNo']-1)*n:params['pageNo']*n]
            body={'totalCount':tot,'items':{'item':d.to_dict('records')}}
            if m=='nototal': body.pop('totalCount')
            return Resp({'response':{'header':{'resultCode':'00'},'body':body}})
        ymd=params['startYmd']; t=pd.Timestamp(ymd)
        if m=='empty' or t.weekday()>4 or ymd<s.first: return Resp(t='<response><header><resultCode>00</resultCode></header><body><items/></body></response>')
        a,c,v=('CTotAmt','CTotCnt',21500) if 'cattle' in url else ('c_1101eTotAmt','c_1101eTotCnt',5474)
        if m=='amtname': a='totAmt'
        g='등외 제외' if m=='gradename' else '등외제외'
        return Resp(t=f'<response><header><resultCode>00</resultCode></header><body><items><item><gradeNm>{g}</gradeNm><{a}>{v}</{a}><{c}>1000</{c}></item></items></body></response>')
def go(h,day,f=None,docs=None,replay=True):
    e=E.Engine(h,at(day),replay=replay); c=e.run(session=f or Fake(),docs=docs,tries=2,wait=0.0)
    return e,json.loads((h/'service/status.json').read_text())
def lat(h): return json.loads((h/'service/latest.json').read_text())['forecasts']
def match(h,e):
    L={x['forecast_id']:x for x in e.forecasts.rows()}; o=lat(h)
    miss=[x['forecast_id'] for x in o if x['forecast_id'] not in L]; dif={}
    for x in o:
        r=L.get(x['forecast_id'])
        if r is None: continue
        if x['predicted_price']!=r['prices'].get('serve',r['prices'].get('final10')): dif['price']=dif.get('price',0)+1
        for k in x:
            if k in r and x[k]!=r[k]: dif[k]=dif.get(k,0)+1
    return len(o),'기록없음',len(miss),'다름',dif
brief=lambda st:(st['exit_code'],st['meaning'],{k:(v.get('status'),v.get('error'),v.get('from')) if isinstance(v,dict) else v for k,v in st['sources'].items()},[(x['step'],x.get('error')) for x in st['steps'] if x['status']!='ok'],st.get('counts'))

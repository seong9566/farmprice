from common import *
n=0
for r in [json.loads(x) for x in open('H2/ledger/forecasts.jsonl')]:
    i=r.get('interval')
    if i and (i['90'][0]>i['80'][0] or i['90'][1]<i['80'][1]): n+=1
print(n)
# 오류 글이 160자에서 잘릴 때 키 일부가 남는가
class B:
    def get(s,*a,**k): raise PermissionError('x'*145+' '+'SECRETKEY123')
h=copy('K'); print(E.Engine(h,at('2026-12-31'),True).collect(B(),1,0)['kamis'])

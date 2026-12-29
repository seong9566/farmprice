from common import *
import requests, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
os.environ['NO_PROXY']=os.environ['no_proxy']='127.0.0.1'
class H(BaseHTTPRequestHandler):
    mode='reset'
    def log_message(s,*a): pass
    def do_GET(s):
        if H.mode=='reset': s.connection.close(); return
        if H.mode=='xmlerr': b='<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg><returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg><returnReasonCode>30</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>'
        if H.mode=='echo': b='{"response":{"header":{"resultCode":"30","resultMsg":"bad key '+os.environ['DATA_GO_KR_SERVICE_KEY']+'"}}}'
        s.send_response(200); s.end_headers(); s.wfile.write(b.encode())
v=ThreadingHTTPServer(('127.0.0.1',0),H); threading.Thread(target=v.serve_forever,daemon=True).start()
def r(n,url,mode=None):
    H.mode=mode; os.environ['FARMPRICE_KAMIS_URL']=url+'/perRegion'; os.environ['FARMPRICE_EKAPE_URL']=url+'/e'; h=copy('key'); e=E.Engine(h,at('2026-12-29')); o=json.dumps(e.collect(tries=2,wait=0),ensure_ascii=False); print(n,o[:560],'\n   키 남음:', 'SECRETKEY123' in o)
u=f'http://127.0.0.1:{v.server_port}'
r('닫힌 포트','http://127.0.0.1:9'); r('끊김',u,'reset'); r('키 오류 XML 200',u,'xmlerr'); r('오류 글이 키를 되돌려 줌',u,'echo')

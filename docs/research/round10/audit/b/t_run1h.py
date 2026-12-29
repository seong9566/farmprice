from common import *
import time
def go(h,day,fake=None,hour=9):
    t=time.time(); e=E.Engine(h,at(day,hour)); c=e.run(fake,offline=fake is None,docs=None,tries=2,wait=0); st=json.loads((h/'service/status.json').read_text()); print(f'== {h.name} {day} code {c} {time.time()-t:.0f}s',st['counts'],[x for x in st['steps'] if x['status']!='ok'],flush=True); return e,st
lat=lambda h:json.loads((h/'service/latest.json').read_text())['forecasts']

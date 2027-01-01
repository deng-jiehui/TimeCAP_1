"""Original NY Fed operation notices. Retain raw replies locally, use public summary quantities only."""
from value_data import CACHE,OUT,sha,Path,read,digest,utc,monotonic,publish,table,ArgumentParser,SEED,SEEDS
from value_sources import save,SESSION
from datetime import date,timedelta
import json,time,requests

SERVICE='https://markets.newyorkfed.org/api/'
DIRECTORY=OUT/'external_rates'/'desk'
RAW=CACHE/'policy_documents'/'operations'
BILL=DIRECTORY/'responses.json'
POINTS={'rp':('rp/results','repo','operations'),
      'tsy':('tsy/all/results/summary','treasury','auctions'),
      'ambs':('ambs/all/results/summary','ambs','auctions'),
      'seclending':('seclending/all/results/summary','seclending','operations')}
START=date(2019,1,1)
END=date(2022,1,6)
BOUND=950
TRIES=3
PAUSE=.55


def groups():
    for y in range(START.year,END.year+1):
        for i in range(1,13,3):
            a=date(y,i,1);b=date(y,i+3,1)if i<10 else date(y+1,1,1)
            if a<=END:yield a.isoformat(),min(END,b-timedelta(days=1)).isoformat()


def endpoint(name,a,b):
    return SERVICE+POINTS[name][0]+'/search.json?startDate='+a+'&endDate='+b


def path(name,a,b):return RAW/(name+'_'+a+'_'+b+'.json')


def entries(name,a,b,content):
    _,group,field=POINTS[name]
    h=json.loads(content)
    rows=h[group][field]
    assert isinstance(rows,list)and len(rows)<BOUND
    for r in rows:
        assert a<=r['operationDate']<=b and r['operationId'].strip()
    return rows


def issue(name,a,b):
    p=path(name,a,b);url=endpoint(name,a,b)
    if not p.exists():
        for i in range(TRIES):
            time.sleep(PAUSE*(2**i))
            try:
                resp=SESSION.get(url,timeout=(9,32))
                resp.raise_for_status()
                assert resp.url==url
                entries(name,a,b,resp.content)
                save(p,resp.content)
                break
            except (requests.RequestException,ValueError):
                if i==TRIES-1:raise
    records=entries(name,a,b,p.read_bytes())
    return dict(service=name,start=a,end=b,source=url,sha256=sha(p),count=len(records))


def conditions():
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),source=SERVICE,
         start=str(START),end=str(END),response_limit=BOUND,attempts=TRIES,pause=PAUSE)


def inventory():
    d=read(BILL);assert d['spec']==conditions()and d['sheet']==sha(BILL.with_suffix('.csv'))
    assert [(q['service'],q['start'],q['end'])for q in d['parts']]==[(k,a,b)for k in POINTS for a,b in groups()]
    for v in d['parts']:
        name=v['service'];l=v['start'];r=v['end'];p=path(name,l,r)
        assert v['source']==endpoint(name,l,r)and sha(p)==v['sha256']
        rows=entries(name,l,r,p.read_bytes());assert len(rows)==v['count']
        for row in rows:yield v,row


def fetch():
    if BILL.exists():
        print('checked',sum(1 for _ in inventory()));return
    start=monotonic();setup=conditions()
    rows=[]
    for key in POINTS:
        for a,b in groups():
            rec=issue(key,a,b)
            rows.append(rec)
            print(utc(),key,a,b,rec['count'],round(monotonic()-start,1),flush=True)
    publish(BILL,dict(spec=setup,parts=rows,sheet=table(BILL.with_suffix('.csv'),rows),
                  utc=utc(),seconds=monotonic()-start))
    print('total',sum(1 for _ in inventory()),flush=True)


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();fetch()

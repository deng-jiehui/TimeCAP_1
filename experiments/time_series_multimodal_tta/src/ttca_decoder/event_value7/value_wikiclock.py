"""One historical, attributable Current events page per distinct forecast clock. Original training period only."""
from value_data import (TASKS,SEED,SETUP,Path,OUT,CACHE,data,sha,digest,read,publish,table,monotonic,utc,
     ArgumentParser,np,DAY,Counter,lru_cache,limits)
from datetime import datetime,timezone
from calendar import month_name
from time import sleep
import requests,json,os
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB

HOST='https://en.wikipedia.org/w/api.php'
AGENT='TimeCAP-research/0.1 (academic historical event analysis; https://github.com/deng-jiehui/TimeCAP_1)'
DELAY=3600
INTERVAL=1.2
PREFIX='Portal:Current events/'
BASE=OUT/'chronicles'
ROOT=CACHE/'chronicles'
PAGE=ROOT/'revisions'
PLAN=BASE/'clocks.json'
DONE=BASE/'snapshots.json'
ATTRIBUTION='English Wikipedia contributors. See individual oldid and history links. CC BY-SA, keep locally.'
MAXLAG=5
RETRY=3


def utc_at(n):return datetime.fromtimestamp(n,timezone.utc)


def page(cut):
    assert cut>DELAY+1
    when=utc_at(cut-DELAY-1)
    title=PREFIX+str(when.year)+' '+month_name[when.month]+' '+str(when.day)
    return dict(title=title,start=when.strftime('%Y-%m-%dT%H:%M:%SZ'),limit=cut-DELAY-1)


def params(cut):
    w=page(cut)
    return dict(action='query',format='json',formatversion=2,prop='revisions',titles=w['title'],
           rvslots='main',rvprop='ids|timestamp|content',rvlimit=1,rvstart=w['start'],rvdir='older',maxlag=MAXLAG)


def decode(cut,raw):
    meta=page(cut)
    if 'error'in raw:raise ValueError(raw['error'].get('code','action'))
    [row]=raw['query']['pages']
    assert row['title']==meta['title']
    if 'missing'in row or 'invalid'in row or not row.get('revisions'):
        return dict(status='no_snapshot')
    [r]=row['revisions']
    stamp=int(datetime.fromisoformat(r['timestamp'].replace('Z','+00:00')).timestamp())
    assert stamp+DELAY<cut and 0<stamp<=meta['limit']
    assert int(row['pageid'])>0 and int(r['revid'])>0
    w=r.get('slots',{}).get('main',{})
    body=w.get('content','')
    if not body.strip()or 'texthidden'in w:return dict(status='withheld')
    return dict(status='ok',revision=r['revid'],previous=r['parentid'],page=row['pageid'],
          timestamp=stamp,ready=stamp+DELAY,source='https://en.wikipedia.org/w/index.php?oldid='+str(r['revid']),
          credits='https://en.wikipedia.org/w/index.php?curid='+str(row['pageid'])+'&action=history',
          content=body,sha=digest(body))


def setup():
    return dict(owner=sha(Path(__file__)),inputs=sha(SETUP),seed=SEED,endpoint=HOST,delay=DELAY,
            action='latest older revision on the UTC page at cutoff minus delay minus one second',
            terms=ATTRIBUTION,interval=INTERVAL,maxlag=MAXLAG,retries=RETRY)


def config():
    start=monotonic();cfg=setup()
    if not PLAN.exists():
        groups={};counts=[]
        for t in TASKS:
            z=data(t);times=z['times'].astype('int64')
            assert len(times)==limits(t)[-1]
            assert np.all((times==0)|(times>DELAY+1))
            ok=times>0
            groups[t]=[int(x)for x in times]
            counts.append(dict(task=t,total=len(times),available=int(ok.sum()),no_cut=int((~ok).sum())))
        dates=sorted({v for g in groups.values()for v in g if v>0},reverse=True)
        assert sum(map(len,groups.values()))==5339
        publish(PLAN,dict(cfg=cfg,clocks=dates,groups=groups,digest=digest([dates,groups]),
             table=table(PLAN.with_suffix('.csv'),counts),seconds=monotonic()-start,utc=utc()))
    d=read(PLAN)
    assert d['cfg']==cfg and d['digest']==digest([d['clocks'],d['groups']])and d['table']==sha(PLAN.with_suffix('.csv'))
    return d


def path(t):return PAGE/(str(t)+'.json')


def archive(t,answer):
    return dict(meta=page(t),cut=t,parameters=params(t),answer=answer,signature=digest(answer),retrieved=utc())


def validate(t):
    d=read(path(t));a=d['answer']
    assert d['cut']==t and d['parameters']==params(t)and d['meta']==page(t)and digest(a)==d['signature']
    if a['status']=='ok':
        assert a['timestamp']+DELAY==a['ready']<t and digest(a['content'])==a['sha']
    else:assert a['status']in ('withheld','no_snapshot')
    return a


class Pull:
    def __init__(self):
        self.s=requests.Session()
        self.s.headers['User-Agent']=AGENT
        self.next=0.

    def get(self,t):
        for i in range(RETRY):
            sleep(max(0.,self.next-monotonic()))
            self.next=monotonic()+INTERVAL
            delay=5*(i+1)
            try:
                r=self.s.get(HOST,params=params(t),timeout=(12,35))
                if r.status_code in (401,403):raise PermissionError('access refused')
                if r.status_code==429:delay=max(60,int(r.headers.get('Retry-After',60)))
                r.raise_for_status()
                return decode(t,r.json())
            except (ValueError,requests.RequestException)as error:
                print(utc(),t,'failed',i+1,type(error).__name__,'backoff',delay,flush=True)
                self.next=monotonic()+delay
                if i+1==RETRY:raise


@contextmanager
def guarded():
    PAGE.mkdir(exist_ok=True,parents=True)
    with (ROOT/'pull.lock').open('a+')as file:
        flock(file,LOCK_EX|LOCK_NB)
        yield


def fetch(mode):
    tic=monotonic()
    all_=config()['clocks'];tranche=all_
    if mode=='sample':
        tranche=sorted({next(v for v in d if v)for d in config()['groups'].values()}|{all_[0],all_[len(all_)//2]})
    assert len(set(all_))==len(all_)
    print(utc(),len(all_),'clocks',len(tranche),'scheduled',sum(path(t).exists()for t in tranche),'cached',flush=True)
    logs={};q=Counter();records=[]
    client=Pull()
    for j,t in enumerate(tranche,1):
        f=path(t)
        if not f.exists():
            if mode=='offline':raise FileNotFoundError(f)
            a=client.get(t)
            publish(f,archive(t,a))
        d=validate(t)
        logs[str(t)]=sha(f)
        status=d['status'];q[status]+=1
        rev=d.get('revision',0);stamp=d.get('timestamp',0)
        records.append(dict(cut=t,status=status,revision=rev,timestamp=stamp,chars=len(d.get('content',''))))
        if mode=='sample'or j%40==0 or j<=3:
            print(utc(),j,'/',len(tranche),page(t)['title'],rev,len(d.get('content','')),dict(q),
                 'seconds',round(monotonic()-tic,1),flush=True)
    if mode=='sample':return
    scope=dict(plan=sha(PLAN),files=logs,counts=dict(q))
    if not DONE.exists():
        publish(DONE,dict(scope=scope,table=table(DONE.with_suffix('.csv'),records),
                seconds=monotonic()-tic,utc=utc()))
    d=read(DONE)
    assert d['scope']==scope and sha(DONE.with_suffix('.csv'))==d['table']
    print(utc(),dict(q),round(monotonic()-tic,2))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('sample','fetch','offline'))
    with guarded():fetch(p.parse_args().stage)

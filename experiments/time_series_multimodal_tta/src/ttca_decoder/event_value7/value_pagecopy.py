"""Recover original line boundaries for the exact Yahoo Finance captures already admitted."""
from value_speechbank import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,np,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,archive,signature,PRESS)
from raw_bodies import (SOURCE as BASE,HISTORY,raw_press,stamp,clean,digest as identifier)
import raw_bodies,gzip,json,os

STORE=CACHE/'page_records'
LOG=OUT/'page_records'
MANIFEST=LOG/'restored.json'
LAG=3600
SUBJECT='news'
COPY='archived_maintext'


def previous():
    return [(BASE/'public/press'/'index.json'),HISTORY/'extra'/'sources.json']


def references():
    x={}
    for f in previous():
        for k,v in read(f)['files'].items():
            if k.endswith('.xz'):
                path=f.parent/k
                x[v['sha256']]=path
    return x


def setup():
    return dict(owner=sha(Path(__file__)),publisher=sha(PRESS),seed=SEED,seconds=LAG,
        raw=sha(Path(raw_bodies.__file__)),upstream=[sha(f)for f in previous()],fields=list(raw_bodies.FIELDS))


def path(name):
    return STORE/(name+'.jsonl.gz'),LOG/(name+'.json')


def write(f,values):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.partial')
    with tmp.open('wb')as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=2)as g:
        for x in values:g.write((json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n').encode('utf-8'))
    if f.exists():
        assert sha(f)==sha(tmp)
        tmp.unlink()
    else:tmp.rename(f)
    return sha(f)


def stream(f):
    with gzip.open(f,'rt',encoding='utf-8')as h:
        for x in h:yield json.loads(x)


def collect(wanted,source,key):
    handled=set()
    for j,q in enumerate(raw_press(source)):
        if q.get('language')!='en'or not all(q.get(k)for k in ('title','url','date_publish','date_download')):continue
        try:
            moments={v:stamp(q[v])for v in ('date_publish','date_modify','date_download')if q.get(v)}
        except (ValueError,TypeError):continue
        ts=max(moments.values())+LAG
        title=' '.join(q['title'].split());blurb=' '.join((q.get('description')or'').split()[:100])
        uid=identifier(['PRESS',ts,title,blurb])[:24]
        if uid not in wanted or uid in handled:continue
        old=wanted[uid]
        if q['url']!=old['url']:continue
        text=q.get('maintext')or''
        if signature(clean(text))!=old['content']:continue
        assert ts==old['ts']and key==old['sha256']and title==old['title']
        assert ts>moments['date_download']
        lines=[clean(v)for v in text.splitlines()if v.strip()]
        assert ' '.join(lines)==old['body']
        handled.add(uid)
        yield dict(uid=uid,when=ts,row=j,url=old['url'],source=key,times=moments,title=title,
               desc=clean(q.get('description')or''),lines=lines,signature=old['content'])
    assert handled==set(wanted),(source,len(wanted),len(handled))


def restore():
    tic=monotonic();cfg=setup()
    if not MANIFEST.exists():
        groups=defaultdict(dict);prior=archive()['docs'];sources=references()
        for uid,d in prior.items():
            if d['stream']==SUBJECT:
                assert d['evidence']==COPY and d['uid']==uid
                groups[d['sha256']][uid]=d
        files={};n=0
        for key,b in sorted(groups.items()):
            f,h=path(key)
            if not h.exists():
                original=sources[key]
                assert sha(original)==key
                val=write(f,collect(b,original,key))
                publish(h,dict(cfg=cfg,digest=val,count=len(b),original=key))
            r=read(h)
            assert r==dict(cfg=cfg,digest=sha(f),count=len(b),original=key)
            files[key]=sha(h);n+=len(b)
            print(utc(),sources[key].name,len(b),round(monotonic()-tic,3),flush=True)
        publish(MANIFEST,dict(cfg=cfg,files=files,count=n,seconds=monotonic()-tic,utc=utc()))
    state()
    print('preserved',read(MANIFEST)['count'])


def state():
    v=read(MANIFEST)
    assert v['cfg']==setup()
    return v


def originals():
    d=state();seen=set()
    for key,mark in d['files'].items():
        f,r=path(key)
        assert sha(r)==mark and sha(f)==read(r)['digest']
        for row in stream(f):
            assert row['uid']not in seen
            seen.add(row['uid'])
            yield row
    assert len(seen)==d['count']


if __name__=='__main__':restore()

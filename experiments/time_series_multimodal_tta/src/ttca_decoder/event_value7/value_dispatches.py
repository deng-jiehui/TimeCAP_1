"""A literal, read-only passage index for open queries. As-of views are a separate mandatory filter.

The retrieval API never uses global corpus frequencies, BM25 scores, or a top-k on the full period.
"""
from value_data import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training)
from value_archive import (archive,MARK,signature,split_body)
from value_brief import brief
from value_assimilate import (history,limit,controls,state,posterior,previous)
from value_sources import save
import value_brief,value_archive,sqlite3,os,re,unicodedata
from contextlib import closing
from fcntl import flock,LOCK_EX,LOCK_NB

ROOT=OUT/'dispatches'
PRIVATE=CACHE/'dispatches'
LABEL='base'
TYPED=('taf','zone')
H=3600
WIDTH=1500
HEAD=180
SCHEMA='porter unicode61 remove_diacritics 2'


def address(kind=LABEL):return PRIVATE/(kind+'.sqlite')


def marker(kind=LABEL):return ROOT/(kind+'.json')


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,archive=sha(MARK),clock=sha(SETUP),typed=list(TYPED),
          sqlite=sqlite3.sqlite_version,tokenizer=SCHEMA,width=WIDTH,head=HEAD,helpers=[sha(Path(v.__file__))
                       for v in (value_brief,value_archive)])


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC',text).replace('\x00',' ').split())


def prepare(db):
    db.execute('PRAGMA threads=1')
    db.execute('PRAGMA cache_size=-96000')
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('CREATE TABLE IF NOT EXISTS releases (rowid INTEGER PRIMARY KEY, identity TEXT UNIQUE NOT NULL, '
        'published INTEGER NOT NULL, publisher TEXT, channel TEXT, raw_key TEXT, digest TEXT, part INTEGER, url TEXT)')
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS articles USING fts5(title,body,tokenize='"+SCHEMA+"')")
    db.execute('CREATE TABLE IF NOT EXISTS settled (basis TEXT PRIMARY KEY, size INTEGER, finished INTEGER)')


def install(db,texts,keys):
    assert len(texts)==len(keys)
    if not keys:return
    db.executemany('INSERT INTO releases VALUES (?,?,?,?,?,?,?,?,?)',keys)
    db.executemany('INSERT INTO articles (rowid,title,body) VALUES (?,?,?)',texts)
    db.commit();texts.clear();keys.clear()


def released():
    a=archive()
    for uid,r in a['views'].items():
        assert uid==r['id']
        for key in r['items']:
            d=a['docs'][key]
            if d['stream']in TYPED:
                # Do not present a second view of the same bulletin as a second independent fact.
                scoped=brief(r,d)
                if not scoped:continue
            else:scoped=d
            assert 0<d['ts']==scoped['ts']<r['cut']
            yield uid,r['cut'],scoped,key


def stream(db,documents):
    # Row order is only for deterministic storage. IDs are never part of a score.
    known={uid:idx for idx,uid in db.execute('SELECT rowid,identity FROM releases')}
    top=max(known.values(),default=0);seen=0
    keys=[];texts=[];refs=defaultdict(list);counts=Counter();index={};unique=set()
    for uid,cut,d,key in documents:
        assert 0<d['ts']<cut
        subj=d['uid']
        if subj not in index:
            assert signature(d['body'])==d['content']
            ids=[]
            for j,(lo,hi)in enumerate(d['ranges']):
                raw=d['body'][lo:hi]
                assert 0<len(raw)<=WIDTH
                text=normalized(raw);title=normalized(d['title'])[:HEAD]
                ident=signature(subj+'|'+str(j)+'|'+signature(text))
                assert ident not in unique
                unique.add(ident)
                if ident in known:
                    rid=known[ident]
                else:
                    top+=1;rid=top
                    keys.append((rid,ident,int(d['ts']),d['issuer'],d['stream'],key,signature(text),j,d['url']))
                    texts.append((rid,title,text))
                ids.append(rid)
                counts[d['stream']]+=1
            index[subj]=tuple(ids)
        refs[uid].extend(index[subj]);seen+=1
        if len(keys)>=2048:install(db,texts,keys)
    install(db,texts,keys)
    assert top==len(unique)==sum(counts.values())and known.keys()<=unique
    assert db.execute('SELECT count(*) FROM articles').fetchone()[0]==top
    assert db.execute('SELECT count(*) FROM releases').fetchone()[0]==top
    meta=dict(sources=len(index),releases=top,assignments=seen,channels=dict(counts))
    return refs,meta


def mapping(access):
    ix=[0];units=[];clock=[];ids=[];tasks=[]
    for t in TASKS:
        u=data(t)
        for j in np.flatnonzero(u['source']!='support'):
            uid=u['ids'][j];seen=access.get(uid,[])
            assert len(set(seen))==len(seen)
            ids.append(uid);clock.append(u['times'][j]);tasks.append(t)
            units.extend(seen);ix.append(len(units))
    assert len(ids)==len(set(ids))and access.keys()<=set(ids)
    return dict(ids=np.array(ids),ix=np.array(ix),rows=np.array(units,dtype=np.int32),
         cut=np.array(clock),tasks=np.array(tasks))


def build(kind,cfg,documents):
    tic=monotonic()
    f=address(kind);out=marker(kind);link=out.with_suffix('.npz')
    if out.exists():
        assert read(out)['cfg']==cfg
        load(kind)
        return
    assert not (OUT/'frozen.json').is_file()
    PRIVATE.mkdir(exist_ok=True,parents=True)
    with f.with_suffix('.lock').open('a+')as lock,closing(sqlite3.connect(f))as db:
        flock(lock,LOCK_EX|LOCK_NB)
        prepare(db)
        base=digest(cfg)
        former=db.execute('SELECT * FROM settled').fetchall()
        if former:assert former[0][0]==base
        else:
            db.execute('INSERT INTO settled VALUES (?,0,0)',(base,))
            db.commit()
        links,info=stream(db,documents)
        db.execute('UPDATE settled SET size=?, finished=1 WHERE basis=?',(info['releases'],base))
        db.commit()
    x=mapping(links)
    if not link.exists():save_npz(link,**x)
    else:
        with np.load(link,allow_pickle=False)as old:
            for k,v in x.items():np.testing.assert_array_equal(old[k],v)
    publish(out,dict(cfg=cfg,info=info,storage=sha(f),issuance=sha(link),
         seconds=monotonic()-tic,utc=utc(),queries=len(x['ids'])))
    print(utc(),kind,info,round(monotonic()-tic,2))


@lru_cache(4)
def load(kind=LABEL):
    path=marker(kind);m=read(path)
    f=address(kind);link=path.with_suffix('.npz')
    assert sha(f)==m['storage']and sha(link)==m['issuance']
    if kind==LABEL:assert m['cfg']==spec()
    with np.load(link,allow_pickle=False)as src:d=dict(src)
    assert len(d['ix'])==1+len(d['ids'])==1+len(d['tasks'])
    table_={uid:j for j,uid in enumerate(d['ids'])}
    d['lookup']=table_
    return d


def ids(d,uid,clock):
    i=d['lookup'][uid]
    assert d['cut'][i]==clock
    a,b=d['ix'][i:i+2]
    return d['rows'][a:b]


def open_archive(kind=LABEL):
    load(kind)
    return sqlite3.connect('file:'+str(address(kind))+'?mode=ro',uri=True)


if __name__=='__main__':
    ArgumentParser().parse_args()
    build(LABEL,spec(),released())

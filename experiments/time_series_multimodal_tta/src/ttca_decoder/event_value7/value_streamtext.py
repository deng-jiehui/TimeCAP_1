"""Local contentless inverted index for free queries. No corpus-wide IDF, rank or scored future counts."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io
from value_public_tape import AREA,LOCAL,HOME,PART,SOURCES,archive,signature,stream
from value_tickbook import timeline,aligned,load as tape,OFFSET,RESOLUTION,LAG,MINUTE,PAUSE,file as tape_file
from value_teacherlog import feed as quotes
from zoneinfo import ZoneInfo
import value_public_tape,value_tickbook,sqlite3
from datetime import timedelta
from value_tapetime import (DAYS,MINIMUM,H,LENGTH,LAGGED,RESERVE,LOCAL_ZONE,REFERENCE,TAG,CLOCK,
    clock,minute,load_ as series)
from value_forumposts import (FINAL,DATABASE,SIGNED,QUALIFIED,DELAY,connection,reports as posts)
from value_partition import load as features,mark as aligned_stamp
import value_forumposts,value_tapetime

HOME_=AREA/'inverted'
MARK=HOME_/'complete.json'
FIN=LOCAL/'terms.sqlite'
TEMP=LOCAL/'terms.loading'
ORDER=LOCAL/'ordered.npz'
CONTEXT=LOCAL/'stream.lock'
LIMIT=20_000
LINK=re.compile(r'(?:https?://|www\.)\S+|@\w+',re.I)
WORDS=re.compile(r"\$?[a-z0-9]+(?:[.'][a-z0-9]+)*")
# The tag occurs in every indexed message. It must never count as topic-specific coverage.
REMOVE={'spy'}
HOUR=3600
WIDE=24*HOUR
PRICE_LIMIT=32
MIN_CHARS=2


def tokenized(msg):
    return [v for v in WORDS.findall(LINK.sub(' ',msg).lower()) if v.lstrip('$')not in REMOVE]


def lexical(terms):
    return [a for a in re.findall('[a-z0-9]+',' '.join(terms))if len(a)>=MIN_CHARS and a not in REMOVE]


def appearance(entry):
    _,_,_,_,msg=entry
    tokens=tokenized(msg)
    signature=sha256(' '.join(tokens).encode()).digest()
    return signature,' '.join(lexical(tokens))


def cfg():
    return dict(code=sha(Path(__file__)),source=sha(FINAL),parent=sha(Path(value_forumposts.__file__)),
            sdk=sqlite3.sqlite_version,order='available,seq',dedup='normalized content in UTC availability day',
            threads=1,limit=LIMIT,seed=SEED,seeds=list(SEEDS),release=DELAY,clock=sha(SETUP))


def create(c):
    c.execute('PRAGMA threads=1')
    c.execute('PRAGMA temp_store=FILE')
    c.execute('PRAGMA cache_size=-32768')
    with c:
        c.execute('CREATE TABLE IF NOT EXISTS progress (spec TEXT,at INTEGER,seq INTEGER,n INTEGER,notes TEXT)')
        c.execute('CREATE TABLE IF NOT EXISTS ref (id INTEGER PRIMARY KEY,seq INTEGER,at INTEGER,stance INTEGER,token BLOB)')
        c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(x, content='', detail=none,columnsize=0,tokenize='ascii')")
        if not c.execute('SELECT 1 FROM progress').fetchone():c.execute('INSERT INTO progress VALUES (?,0,0,0,?)',(digest(cfg()),'{}'))


def flush(c,queue,at,seq,count,notes):
    with c:
        c.executemany('INSERT INTO ref VALUES (?,?,?,?,?)',(r[:5]for r in queue))
        c.executemany('INSERT INTO terms(rowid,x) VALUES (?,?)',((r[0],r[-1])for r in queue))
        c.execute('UPDATE progress SET at=?,seq=?,n=?,notes=?',(at,seq,count,json.dumps(notes,sort_keys=True)))


def build(c,src):
    create(c)
    s,last,prior,n,notes=c.execute('SELECT * FROM progress').fetchone()
    assert s==digest(cfg())
    notes=Counter(json.loads(notes))
    day=last//DAY
    seen=set(x[0]for x in c.execute('SELECT token FROM ref WHERE at>=?',(int(day*DAY),)))
    q=[];at=last;seq=prior
    for row in src.execute('SELECT seq,available,stamp,stance,body FROM comments WHERE (available,seq)>(?,?) '
                              'ORDER BY available,seq',(last,prior)):
        seq,at,stamp,v,body=row
        assert (at,seq)>(last,prior) and at==(stamp+999)//1000+DELAY
        if day!=at//DAY:
            assert day<at//DAY
            day=at//DAY;seen=set()
        sign,lit=appearance(row)
        notes['visited']+=1
        if not lit:notes['empty']+=1
        elif sign in seen:notes['duplicate']+=1
        else:
            n+=1
            seen.add(sign)
            q.append((n,seq,at,v,sign,lit))
            notes['kept']+=1
        if notes['visited']%LIMIT==0:
            flush(c,q,at,seq,n,notes)
            q=[]
            if notes['visited']%(10*LIMIT)==0:print(utc(),notes,flush=True)
        last,prior=at,seq
    flush(c,q,at,seq,n,notes)
    assert notes['visited']==n+notes['empty']+notes['duplicate']==src.execute('SELECT count(*) FROM comments').fetchone()[0]
    assert c.execute('SELECT count(*),max(id) FROM ref').fetchone()==(n,n)
    with c:c.execute("INSERT INTO terms(terms) VALUES ('integrity-check')")
    assert c.execute('PRAGMA quick_check').fetchone()==('ok',)
    out=np.fromiter(c.execute('SELECT seq,at,stance FROM ref ORDER BY id'),dtype=[('seq','i8'),('at','i8'),('vote','i1')],count=n)
    assert (np.diff(out['at'])>=0).all()and out['at'].max()<timeline().max()
    if not ORDER.exists():save_npz(ORDER,**{k:out[k]for k in out.dtype.names})
    else:
        with np.load(ORDER,allow_pickle=False)as d:
            for k in out.dtype.names:np.testing.assert_array_equal(d[k],out[k])
    return dict(notes)


def run():
    tic=monotonic()
    if MARK.exists():verify();return
    assert not (OUT/'frozen.json').exists()
    if FIN.exists()and not TEMP.exists():os.rename(FIN,TEMP)
    c=sqlite3.connect(TEMP)
    try:
        with connection()as raw:numbers=build(c,raw)
    finally:c.close()
    assert not FIN.exists()
    os.rename(TEMP,FIN)
    publish(MARK,dict(spec=cfg(),digest=sha(FIN),order=sha(ORDER),counts=numbers,seconds=monotonic()-tic,utc=utc()))
    print(utc(),numbers)


@lru_cache(1)
def verify():
    state=read(MARK)
    assert state['spec']==cfg()and sha(FIN)==state['digest']and sha(ORDER)==state['order']
    with np.load(ORDER,allow_pickle=False)as d:m=dict(d)
    for v in m.values():v.setflags(write=False)
    return m


@contextmanager
def open_terms():
    t=verify()
    con=sqlite3.connect('file:'+str(FIN)+'?mode=ro&immutable=1',uri=True)
    try:yield con,t
    finally:con.close()


def scope(t,cut,span):
    assert 0<span and cut<=timeline().max()
    return tuple(t['at'].searchsorted(np.asarray([cut-span,cut],int),'left').tolist())


def match(con,t,cut,words,span=WIDE,cap=PRICE_LIMIT,op='OR'):
    assert op in ('OR','AND')and cap>0
    left,right=scope(t,cut,span)
    if right==left:return np.zeros(0,int)
    if words is None:ids=np.arange(right-1,max(left,right-cap)-1,-1,dtype=int)
    else:
        terms=sorted(set(lexical(tokenized(words))))
        if not terms:return np.zeros(0,int)
        term=(' '+op+' ').join('"'+s+'"'for s in terms)
        ids=np.fromiter((v[0]-1 for v in con.execute('SELECT rowid FROM terms WHERE terms MATCH ? AND rowid>? '
             'AND rowid<=? ORDER BY rowid DESC LIMIT ?',(term,left,right,cap))),int)
    assert ((ids>=left)&(ids<right)).all()and (np.diff(ids)<0).all() and len(ids)<=cap
    assert ((t['at'][ids]<cut)&(t['at'][ids]>=cut-span)).all()
    return ids


if __name__=='__main__':
    ArgumentParser().parse_args()
    with CONTEXT.open('a')as f:flock(f,LOCK_EX|LOCK_NB);run()

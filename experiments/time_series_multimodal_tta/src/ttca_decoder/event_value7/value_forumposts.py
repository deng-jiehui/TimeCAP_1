"""Searchable local publication receipts. Read-only at prediction; preserve each timestamped record once."""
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

LABEL='forums'
FINAL=AREA/'forum.json'
DATABASE=LOCAL/'comments.sqlite'
TEMP=LOCAL/'comments.working'
ZONE=ZoneInfo('America/New_York')
PATTERN='%Y/%m/%d %H:%M:%S'
NAMES=['','Sentence','Timestamp','DateTime','Sentiment']
SIGNED={'Bearish':-1,'None':0,'Bullish':1}
QUALIFIED=re.compile(r'\$spy\b',re.I)
DELAY=15*MINUTE
BLOCK=50_000
COMMIT=10_000


def parse(row,bound,counters):
    if len(row)!=5 or not row[2].isdigit():counters['malformed']+=1;return None
    stamp=int(row[2])
    ts=(stamp+999)//1000+DELAY
    if ts>=bound:return None
    counters['within']+=1
    reported=datetime.fromtimestamp(stamp//1000,ZONE).strftime(PATTERN)
    if reported!=row[3]:counters['clock mismatch']+=1;return None
    if row[4]not in SIGNED:counters['unknown vote']+=1;return None
    body=row[1].strip()
    if not QUALIFIED.search(body)or '\x00'in body:
        counters['missing asset']+=1;return None
    return ts,stamp,SIGNED[row[4]],body


def commit(c,rows,at,counts):
    with c:
        c.executemany('INSERT INTO comments(seq, available, stamp, stance, body) VALUES(?,?,?,?,?)',rows)
        c.execute('UPDATE progress SET pos=?, counts=?',(at,json.dumps(dict(counts),sort_keys=True)))
    if at%BLOCK==0:print(utc(),at,counts['within'])


def record(db,cfg,bound):
    db.execute('PRAGMA threads=1')
    db.execute('PRAGMA temp_store=FILE')
    if not db.execute("SELECT name FROM sqlite_master WHERE name='progress'").fetchone():
        with db:
            db.execute('CREATE TABLE comments(seq INTEGER PRIMARY KEY,available INTEGER NOT NULL,'
                       'stamp INTEGER NOT NULL,stance INTEGER NOT NULL,body TEXT NOT NULL)')
            db.execute('CREATE TABLE progress(signature TEXT, pos INTEGER, counts TEXT)')
            db.execute('INSERT INTO progress VALUES (?,0,?)',(digest(cfg),'{}'))
    key,last,values=db.execute('SELECT signature,pos,counts FROM progress').fetchone()
    assert key==digest(cfg)
    counts=Counter(json.loads(values));pending=[]
    with stream(LABEL)as f:
        rows=csv.reader(f);assert next(rows)==NAMES
        for n,row in enumerate(rows,1):
            if n<=last:continue
            q=parse(row,bound,counts)
            if q:
                pending.append((n,*q))
                counts[str(q[2])]+=1
            if n%COMMIT==0:
                commit(db,pending,n,counts)
                pending=[]
    commit(db,pending,n,counts)
    with db:
        db.execute('CREATE INDEX IF NOT EXISTS ready ON comments(available,seq)')
    assert db.execute('PRAGMA quick_check').fetchone()==('ok',)
    first,end,size=db.execute('SELECT min(available),max(available),count(*) FROM comments').fetchone()
    assert size==sum(counts[str(k)]for k in (-1,0,1))and 0<first<end<bound
    return dict(first=first,end=end,n=size,checks=dict(counts))


def spec():
    return dict(code=sha(Path(__file__)),raw=sha(archive(LABEL).with_suffix('.json')),seed=SEED,
         seeds=list(SEEDS),delay=DELAY,zone=str(ZONE),max_exclusive=int(timeline().max()),
         clock=sha(SETUP),labels=SIGNED,raw_text='Only local use. No edited version history.')


def build():
    tic=monotonic()
    if FINAL.exists():check_();return
    assert not (OUT/'frozen.json').exists()
    config=spec()
    if not TEMP.exists()and DATABASE.exists():os.link(DATABASE,TEMP)
    c=sqlite3.connect(str(TEMP))
    try:out=record(c,config,config['max_exclusive'])
    finally:c.close()
    if not DATABASE.exists():os.link(TEMP,DATABASE)
    assert os.path.samefile(TEMP,DATABASE)
    TEMP.unlink()
    publish(FINAL,dict(settings=config,checksum=sha(DATABASE),registry=out,seconds=monotonic()-tic,utc=utc()))
    print(utc(),out)


@lru_cache(1)
def check_():
    m=read(FINAL)
    assert m['settings']==spec()and m['checksum']==sha(DATABASE)
    return m['registry']


@contextmanager
def connection():
    check_()
    c=sqlite3.connect('file:'+str(DATABASE)+'?mode=ro&immutable=1',uri=True)
    try:yield c
    finally:c.close()


def reports(c,cut,span=DAY):
    assert 0<span and cut<=spec_end()
    for seq,at,stamp,v,body in c.execute('SELECT seq,available,stamp,stance,body FROM comments '
              'WHERE available>=? AND available<? ORDER BY available,seq',(int(cut-span),int(cut))):
        assert cut-span<=at<cut and at==(stamp+999)//1000+DELAY
        yield seq,at,stamp,v,body


@lru_cache(1)
def spec_end():return int(timeline().max())


if __name__=='__main__':
    ArgumentParser().parse_args()
    with (LOCAL/'forum.lock').open('a')as guard:flock(guard,LOCK_EX|LOCK_NB);build()

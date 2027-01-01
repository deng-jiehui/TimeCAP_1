"""Independently timestamped market-screen archive. Cache selected weekly members, no future week payloads."""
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
from value_public_tape import fetch,REPO

LABEL='brtnsmth/intraday-market-data'
VERSION=374
TOTAL=828274506
ORIGIN=REPO+LABEL+'?datasetVersionNumber='+str(VERSION)
ETAG='3fd8ec2b5e8012b617d1eabce9df6a27'
END=110000
FIRST_WEEK='2020 02 01'
LAST_WEEK='2022 01 07'
SUFFIX=re.compile(r'^Zipped data (\d{4})/TOS Kaggle data week ending (\d{4} \d{2} \d{2})\.csv$')
ROOT=LOCAL/'snapshots'
NOTE=ROOT/'index.json'
SIZE=6*1024**2
BUSY=ROOT/'lock'


def part(name,lo,hi,offline):
    p=ROOT/(name+'.chunk')
    if p.exists():
        body=p.read_bytes()
        assert len(body)==hi-lo
        return body
    if offline:raise FileNotFoundError(name)
    for attempt in range(5):
        try:
            body,etag=fetch(ORIGIN,lo,hi,TOTAL)
            assert etag.strip('"')==ETAG
            save(p,body)
            return body
        except Exception as e:
            if attempt==4:raise RuntimeError('Segment unavailable '+name)from None
            print(utc(),name,'retry',type(e).__name__)
            time.sleep(2+attempt*3)


def entries(tail):
    with ZipFile(io.BytesIO(tail))as handle:
        files=handle.infolist()
    a=[];seen={}
    for j,f in enumerate(files):
        g=SUFFIX.match(f.filename)
        if not g:continue
        stamp=g.group(2)
        if not FIRST_WEEK<=stamp<=LAST_WEEK:continue
        if stamp in seen:
            assert seen[stamp]==(f.CRC,f.file_size)
            continue
        seen[stamp]=(f.CRC,f.file_size)
        a.append(dict(key=f.filename,label=stamp,crc=f.CRC,size=f.file_size,
                start=TOTAL-END+f.header_offset,stop=TOTAL-END+files[j+1].header_offset))
    assert min(seen)==FIRST_WEEK and max(seen)==LAST_WEEK
    for x in a:assert 0<x['start']<x['stop']<TOTAL-END
    return a


class MemberFile(io.RawIOBase):
    """Read only the portion covered by a downloaded week block, plus the original ZIP directory."""
    def __init__(self,segments):
        super().__init__()
        self.segments=segments;self.pos=0

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos

    def seek(self,pos,whence=0):
        where=(0,self.pos,TOTAL)[whence]+pos
        if where<0:raise OSError('invalid archive address')
        self.pos=where
        return where

    def read(self,n=-1):
        end=TOTAL if n<0 else min(TOTAL,self.pos+n)
        pieces=[]
        while self.pos<end:
            f=next((r for r in self.segments if r[0]<=self.pos<r[1]),None)
            if f is None:raise ValueError('unrequested ZIP region')
            start,stop,key=f
            size=min(end,stop)-self.pos
            with (ROOT/(key+'.chunk')).open('rb')as fd:
                fd.seek(self.pos-start);raw=fd.read(size)
            assert len(raw)==size
            pieces.append(raw);self.pos+=size
        return b''.join(pieces)


def layout(records):
    # The duplicated new-year member has an identical CRC and is left out.
    spans=[]
    for row in sorted(records,key=lambda r:r['start']):
        if spans and spans[-1][1]==row['start']:spans[-1]=(spans[-1][0],row['stop'])
        else:spans.append((row['start'],row['stop']))
    chunks=[(TOTAL-END,TOTAL,'directory')]
    for low,high in spans:
        for start in range(low,high,SIZE):
            chunks.append((start,min(start+SIZE,high),str(start)))
    return chunks


def config():
    return dict(code=sha(Path(__file__)),place=HOME+LABEL,archive=ORIGIN,size=TOTAL,tag=ETAG,first=FIRST_WEEK,
             last=LAST_WEEK,seed=SEED,seeds=list(SEEDS),parent=sha(Path(value_public_tape.__file__)))


def gather(offline):
    if NOTE.exists():checked();return
    start=monotonic()
    tail=part('directory',TOTAL-END,TOTAL,offline)
    members=entries(tail);chunks=layout(members)
    hashes={}
    for a,b,k in chunks:
        hashes[k]=hashkey(part(k,a,b,offline))
        print(utc(),k,len(hashes),'of',len(chunks))
    with MemberFile(chunks)as f,ZipFile(f)as z:
        for r in members:
            v=z.getinfo(r['key'])
            assert v.CRC==r['crc']and v.file_size==r['size']
            with z.open(v)as block:
                part_=block.readline(180).decode('utf-8-sig',errors='replace')
            r['header']=part_.strip()
    save(NOTE,dict(settings=config(),hashes=hashes,members=members,utc=utc(),seconds=monotonic()-start))
    print(utc(),len(members),'weekly files',len({r['header']for r in members}),'headers')


@lru_cache(1)
def checked():
    r=read(NOTE)
    assert r['settings']==config()
    for a,b,k in layout(r['members']):
        p=ROOT/(k+'.chunk')
        assert p.stat().st_size==b-a and sha(p)==r['hashes'][k]
    return r['members']


@contextmanager
def open_source():
    members=checked()
    with MemberFile(layout(members))as f,ZipFile(f)as z:yield z,members


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true');a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with BUSY.open('a')as f:flock(f,LOCK_EX|LOCK_NB);gather(a.offline)

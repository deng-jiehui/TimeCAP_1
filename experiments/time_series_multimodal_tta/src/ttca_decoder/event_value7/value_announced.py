"""A district issued a notice. Never assert it is still active. Resolve each UGC segment separately."""
from value_data import (OUT,CACHE,DAY,Path,sha,digest,read,publish,monotonic,utc,Counter,ArgumentParser,
                        data,TASKS,SETUP,lru_cache)
from value_local import PILS,signature,save
from replay_archive import RAW,LOCAL
from datetime import datetime,timezone
import re,json,gzip

NOTE=OUT/'discovery/issued/ledger.json'
LEDGER=CACHE/'issued/notices.json.gz'
# Publisher metadata only. Counties containing the city center. Historical forecast districts from PILS.
PAIRS={'NYZ072':'NYC061','CAZ006':'CAC075','TXZ213':'TXC201'}
MAX_AGE=DAY
BUFFER=1800
LINE=re.compile(r'(?<![A-Z0-9])([A-Z]{2}[CZ]\d{3}(?:>\d{3})?-(?:\s*(?:[A-Z]{2}[CZ])?\d{3}(?:>\d{3})?-)*)'
                r'\s*(\d{6})-\s*((?:/O\.[A-Z]{3}\.K[A-Z0-9]{3}\.[A-Z]{2}\.[A-Z]\.\d{4}\.'
                r'\d{6}T\d{4}Z-\d{6}T\d{4}Z/\s*)+)')
ENTRY=re.compile(r'/O\.([A-Z]{3})\.K([A-Z0-9]{3})\.([A-Z]{2})\.([A-Z])\.(\d{4})\.'
                  r'(\d{6}T\d{4}Z)-(\d{6}T\d{4}Z)/')
FMT='%y%m%dT%H%MZ'


def codes(phrase):
    area=None
    values=set()
    for token in phrase.rstrip('-').split('-'):
        cell=re.fullmatch(r'([A-Z]{2}[CZ])?(\d{3})(?:>(\d{3}))?',token.strip())
        if not cell:return set()
        area=cell[1]or area
        if not area:return set()
        begin=int(cell[2]);end=int(cell[3]or cell[2])
        if begin<1 or end<begin or end>999:return set()
        values.update(f'{area}{j:03}'for j in range(begin,end+1))
    return values


def clock(v):
    if v=='000000T0000Z':return 0
    return int(datetime.strptime(v,FMT).replace(tzinfo=timezone.utc).timestamp())


def notice(d,office,zone):
    # Only NEW records prove that a new advisory was issued. Ignore tests and open-ended timing.
    for match in LINE.finditer(d['body']):
        hit=codes(match[1]).intersection({zone,PAIRS[zone]})
        if not hit:continue
        for action,site,phenomenon,level,event,lo,hi in ENTRY.findall(match[3]):
            if site!=office or action!='NEW':continue
            try:start,end=clock(lo),clock(hi)
            except ValueError:continue
            at=int(d['ts'])+BUFFER
            if not 0<start<end or end<=at:continue
            if not abs(start-at)<7*DAY or not 0<end-at<=14*DAY:continue
            yield dict(office=office,region=zone,matched=sorted(hit),event=event,hazard=phenomenon,
                       level=level,printed_start=start,printed_end=end,at=at)


def usable(event,issue,start,end):
    # Timeliness is evaluated against the initially printed interval, not the eventual expiry.
    return (0<issue-event['at']<=MAX_AGE and issue<=start<end and
            event['printed_start']<end and event['printed_end']>start)


def settings():
    assert read(LOCAL)['sha256']==sha(RAW)
    return dict(index=sha(LOCAL),setup=sha(SETUP),program=sha(Path(__file__)),buffer=BUFFER,maximum=MAX_AGE,
            zone=PAIRS,meaning='issued, original announced overlap; no current status information')


def build():
    tick=monotonic()
    cfg=settings()
    if NOTE.exists():
        assert read(NOTE)['cfg']==cfg and sha(LEDGER)==read(NOTE)['output']
        return
    zones=[(pil[3:],z)for pil,z in PILS.values()]
    dates=[data(t)['times']for t in TASKS if t in PILS]
    lo,hi=min(v.min()for v in dates)-MAX_AGE,max(v.max()for v in dates)
    docs={};events=[];seen=set();counts=Counter();totals=Counter()
    for row in RAW.open():
        if '"active"'not in row:continue
        d=json.loads(row)
        if d['stream']!='active'or not lo<d['ts']+BUFFER<hi:continue
        assert d['issuer']=='NWS'and d['content']==signature(d['body'])
        totals['issued_or_updated']+=1
        for site,z in zones:
            if '.K'+site+'.'not in d['body']:continue
            for event in notice(d,site,z):
                uid=d['content']
                token=digest([uid,event])
                if token in seen:continue
                seen.add(token)
                docs.setdefault(uid,d)
                events.append(dict(event,source=uid))
                counts[z]+=1
    events.sort(key=lambda e:e['at'])
    assert len(seen)>0
    blob=json.dumps(dict(documents=docs,events=events),sort_keys=True).encode()
    if LEDGER.is_file():assert gzip.decompress(LEDGER.read_bytes())==blob
    else:save(LEDGER,gzip.compress(blob,mtime=0))
    meta=dict(counts=counts,documents=len(docs),**totals)
    publish(NOTE,dict(cfg=cfg,output=sha(LEDGER),metadata=meta,seconds=monotonic()-tick,utc=utc()))
    print(utc(),meta)


@lru_cache(1)
def ledger():
    meta=read(NOTE)
    assert meta['cfg']==settings()and meta['output']==sha(LEDGER)
    return json.loads(gzip.decompress(LEDGER.read_bytes()))


def available(t):
    if t not in PILS:return {}
    z=data(t)
    zone=PILS[t][1]
    events=[e for e in ledger()['events']if e['region']==zone]
    offers={}
    for i,(a,b,c)in enumerate(zip(z['times'],z['start'],z['end'],strict=True)):
        matches=[e for e in events if usable(e,a,b,c)]
        if matches:offers[i]=matches
    return offers


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
    for task in PILS:print(task,len(available(task)))

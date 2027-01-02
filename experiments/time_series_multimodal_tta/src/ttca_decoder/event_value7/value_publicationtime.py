"""Distinguish archive name, WMO time, printed local issue clock and forecast period."""
from value_rainwire import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw)
from value_pointshelf import pfm
from value_sources import save as safe
from collections import namedtuple

LAG=30*MINUTE
WMO=re.compile(r'^(FXUS04|CDUS[0-9]{2}) (K[A-Z]{3}) ([0-9]{2})([0-9]{2})([0-9]{2})(?: (\w{3}))?$')
Issue=namedtuple('Issue','source member sent header posted at tag variant sha text')


def seconds(x):return int(x.timestamp())


def clean(buf):return '\n'.join(l.rstrip()for l in buf.decode('ascii','replace').splitlines()).strip()


def issue(product,source,member,sent,buf):
    text=clean(buf)
    lines=[' '.join(l.split())for l in text.splitlines()if l.strip()][:10]
    if product not in lines[:5]:raise ValueError('header')
    keys=[v for v in (WMO.fullmatch(l)for l in lines[:4])if v]
    if len(keys)!=1:raise ValueError('WMO')
    k=keys[0];office=k[2];variant=k[6]or ''
    if product==QUANT and (k[1]!='FXUS04'or office!='KWBC'):raise ValueError('agency')
    arch=datetime.fromtimestamp(sent,UTC)
    stamp=arch.replace(hour=int(k[4]),minute=int(k[5]),second=0)
    opts=[stamp+timedelta(days=d)for d in (-1,0,1)]
    header=[seconds(t)for t in opts if t.day==int(k[3])]
    printed=[]
    for line in lines:
        if pfm.STAMP.match(line):
            printed.append(seconds(pfm.printed(line).replace(tzinfo=UTC)))
    if len(header)!=1 or len(printed)!=1:raise ValueError('timestamp')
    ticks=[sent,*header,*printed]
    if max(ticks)-min(ticks)>2*H:raise ValueError('clock spread')
    return Issue(source,member,sent,header[0],printed[0],max(ticks)+LAG,office,variant,sha256(buf).hexdigest(),text)


def late(row,boundary,extra=0):return row.at+extra>=boundary


def raw_text(source,member):
    with zipfile.ZipFile(ARCHIVE/source)as z:return z.read(z.infolist()[member])


def receipt(row):
    return dict(source=row.source,member=row.member,archived=row.sent,wmo=row.header,printed=row.posted,
                 available=row.at,variant=row.variant,agency=row.tag,sha=row.sha)


def verify(row):
    buf=raw_text(row['source'],row['member'])
    assert sha256(buf).hexdigest()==row['sha']
    return clean(buf)


def records(k,counts):
    seen=set()
    for fields in raw(k):
        try:row=issue(k,*fields)
        except ValueError as error:counts[str(error)]+=1;continue
        if row.sha in seen:counts['duplicate']+=1;continue
        seen.add(row.sha)
        counts['verified']+=1
        yield row

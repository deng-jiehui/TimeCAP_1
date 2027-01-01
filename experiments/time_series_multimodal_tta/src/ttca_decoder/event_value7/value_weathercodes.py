"""Original observation only. No retrospective fields, expiry repairs or outcomes."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,CACHE,
      monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_mosaic import SITES,REGIONS,locations
from value_sources import SESSION,save,hashkey
from value_outreach import FILE,CASES,PLAN,plans_ as prompts
import value_outreach,value_mosaic
import re,json,csv,os,gzip,io,time,requests
from urllib.parse import urlencode,urlparse,urljoin
from datetime import datetime,timezone,timedelta
from collections import OrderedDict
from hashlib import sha256
from fcntl import flock,LOCK_EX,LOCK_NB
from contextlib import contextmanager
from zoneinfo import ZoneInfo
from math import radians,degrees,atan2,cos,sin,asin,hypot
from value_corridor import (AREA,STATIONS,LOCAL,START,STOP,SERVICE,POINTS,BASE,exclusive,fetch,
   geodesic,window,sites,date_clock)
from value_bulletin import GROUPS
import value_corridor,value_bulletin
from value_specials import REGISTRY,streams,config as raw_spec
import value_specials

BOOK=AREA/'transcripts'
DONE=BOOK/'complete.json'
HOUR=3600
WAIT=HOUR//2
WINDOW=13
UTC=timezone.utc
NA=float('nan')
COVER= re.compile(r'^(BKN|OVC|VV)(\d{3})(?:CB|TCU)?$')
VIS=re.compile(r'(?<!\S)(?:(\d) )?[MP]?(\d+)(?:/(\d+))?SM(?:\s|$)')
THERM=re.compile(r'(?<!\S)(M?\d\d)/(M?\d\d)(?:\s|$)')
WIND=re.compile(r'(?<!\S)(\d{3}|VRB)(\d\d\d?)(?:G(\d\d\d?))?KT(?:\s|$)')
ALT=re.compile(r'(?<!\S)A(\d{4})(?:\s|$)')
HEADER=re.compile(r'^(?:(?:SPECI|METAR) )?K([A-Z0-9]{3}) (\d{6})Z(?:\s|$)')
WET=re.compile(r'^([+-])?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)+(?:BR|FG)?$')
FIELDS=('precipitation code','rain or drizzle','thunderstorm','showers','frozen precipitation','fog or mist',
        'heavy precipitation','visibility statute miles','cloud ceiling hundreds of feet','air temperature C',
        'dewpoint difference C','altimeter hundredths inch','wind speed knots','wind gust excess knots',
        'wind eastward knots','wind northward knots')
WET_SIZE=7
REASONS=('reconstruction','correction','clock','station','other','ambiguous','original')
LATENCY='A report at time r enters [t-90 min, t-30 min) for cutoff t, plus older disjoint hours.'


def state(code,when,text):
    if 'IEM_'in text or 'MADIS'in text:return 'reconstruction'
    if not text or '\ufffd'in text:return 'other'
    v=text.partition(' RMK')[0]
    # Only explicit delayed/corrected/missing flags; CLR and other regular tokens are legitimate.
    if {'NIL','RTD','COR','AMD'}&set(v.split()) or re.search(r'\bCC[A-Z]\b',text):return 'correction'
    h=HEADER.match(v)
    if h is None:return 'other'
    if h.group(1)!=code:return 'station'
    if h.group(2)!=when[8:10]+when[11:13]+when[14:16]:return 'clock'
    return 'original'


def celsius(word):return float(word.replace('M','-'))


def split(text):
    v=text.partition(' RMK')[0]
    parts=v.split()
    precip=[w for w in parts if WET.fullmatch(w)]
    rain=any('RA'in w or 'DZ'in w for w in precip)
    thunder=any(w.strip('+-').startswith(('TS','VCTS'))for w in parts)
    shower=any('SH'in w for w in precip)
    snow=any(any(z in w for z in ('SN','SG','IC','PL','GR','GS','FZ'))for w in precip)
    fog=any(w in ('BR','FG','MIFG','FZFG','BCFG','PRFG')for w in parts)
    heavy=any(w.startswith('+')for w in precip)
    height=[int(u[2])for w in parts if (u:=COVER.match(w))]
    ceiling=min(height)if height else (250 if any(w.startswith(('CLR','SKC','SCT','FEW'))for w in parts)else NA)
    vis=VIS.search(v)
    dist=NA
    if vis:
        den=int(vis[3] or '1')
        if den:dist=int(vis[1]or'0')+int(vis[2])/den
    q=THERM.search(v)
    temp,spread=(celsius(q[1]),celsius(q[1])-celsius(q[2]))if q else (NA,NA)
    a=ALT.search(v)
    alt=int(a[1])if a and 2600<=int(a[1])<=3350 else NA
    speed=gust=u=north=NA
    w=WIND.search(v)
    if w:
        speed=int(w[2]);gust=int(w[3])-speed if w[3]else 0
        if w[1]!='VRB'and int(w[1])<=360:
            angle=radians(int(w[1]))
            u,north=-speed*sin(angle),-speed*cos(angle)
    return (bool(precip),rain,thunder,shower,snow,fog,heavy,dist,ceiling,temp,spread,alt,speed,gust,u,north)


def target(name):
    associated=[t for t in TASKS if name in {REGIONS[o]for o in locations(t)if o in REGIONS}]
    q=np.unique(np.concatenate([data(t)['times']for t in associated]))
    return q.astype(np.int64)


def extract(station,rows,times):
    # Reject both records if a provider supplies two different versions at the same observation clock.
    reports={};counts=Counter()
    for r,(when,body) in rows:
        if when in reports:
            counts['ambiguous']+=1+(reports[when]is not None)
            reports[when]=None
        else:reports[when]=(r,body)
    ok=[]
    for when,item in reports.items():
        if not item:continue
        r,text=item
        why=state(station,when,text)
        counts[why]+=1
        if why=='original':ok.append((date_clock(when),r,text))
    assert sum(counts.values())==len(rows)
    ticks=np.array([q[0]for q in sorted(ok)],np.int64)
    right=times[:,None]-WAIT-HOUR*np.arange(WINDOW)
    left=right-HOUR
    end=np.searchsorted(ticks,right)
    start=np.searchsorted(ticks,left)
    n=end-start
    ix=end-1
    x=np.full((*end.shape,len(FIELDS)),np.nan,dtype=np.float32)
    lines=np.full(end.shape,-1,np.int32)
    stamp=np.zeros(end.shape,np.int64)
    ok.sort()
    for i,j in zip(*np.nonzero(n),strict=True):
        ts,num,body=ok[ix[i,j]]
        assert left[i,j]<=ts<right[i,j]
        x[i,j]=split(body)
        lines[i,j]=num;stamp[i,j]=ts
    return dict(clock=times,stamp=stamp,x=x,count=n,row=lines),dict(counts)


def cfg():
    return dict(program=sha(Path(__file__)),archive=sha(REGISTRY),seed=SEED,source=sha(SETUP),
        hours=WINDOW,buffer=WAIT,fields=list(FIELDS),admission=LATENCY)


def run():
    spec=cfg();start=monotonic()
    if DONE.is_file():
        assert read(DONE)['spec']==spec
        return
    assert not(OUT/'frozen.json').exists()
    registry=read(REGISTRY);groups=registry['districts']
    centers={k:r for r,items in groups.items()for k in items}
    assert sum(map(len,groups.values()))==len(centers)
    days={r:target(r) for r in groups}
    seen={};all_=Counter()
    for batch,(codes,items)in enumerate(streams()):
        needed=set()
        for k in codes:
            about=BOOK/(k+'.json')
            if not about.is_file():needed.add(k)
        records=defaultdict(list)
        if needed:
            for r,(k,at,body)in enumerate(items):
                if k in needed:records[k].append((r,(at,body)))
        for k in codes:
            meta=BOOK/(k+'.json')
            file=BOOK/(k+'.npz')
            if k in needed:
                v,c=extract(k,records[k],days[centers[k]])
                publish(meta,dict(key=digest(spec),batch=batch,station=k,sha=save_npz(file,**v),counts=c,
                   reports=len(records[k]),used=int((v['row']>=0).sum()),capacity=v['row'].size))
            q=read(meta)
            assert q['sha']==sha(file)and q['key']==digest(spec)and q['batch']==batch
            assert q['reports']==registry['reports'].get(k,0)
            seen[k]=sha(meta)
            all_.update(q['counts'])
        print(utc(),codes,all_['original'],round(monotonic()-start,1),flush=True)
    assert sum(all_.values())==registry['total']and set(seen)==set(centers)
    print(utc(),dict(all_))
    publish(DONE,dict(spec=spec,files=seen,counts=dict(all_),utc=utc(),seconds=monotonic()-start))


@lru_cache(51)
def observation(code):
    q=read(DONE)
    meta=BOOK/(code+'.json');path=BOOK/(code+'.npz')
    assert q['spec']==cfg() and q['files'][code]==sha(meta) and sha(path)==read(meta)['sha']
    with np.load(path,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    ArgumentParser().parse_args();run()

"""Publisher adapter for surveillance bulletins. Evidence spans must be present verbatim in the body."""
from value_archive import (OUT,Path,CACHE,read,archive,MARK,sha,utc,monotonic,
                       digest,publish,table,Counter,defaultdict,gzip,json,signature,lru_cache)
from value_data import SEED
from value_sources import save
from datetime import datetime,timezone
import re

ROOT=OUT/'catalogue/verified_observations'
REPORT=ROOT/'weekly.json'
CONTENT=CACHE/'weekly_claims.json.gz'
# Different denominators or diagnoses are different instruments, including the pandemic-era change.
PI='US deaths attributed to pneumonia and influenza NCHS percent'
PIC='US deaths attributed to pneumonia influenza and COVID-19 NCHS percent'
POS='US clinical laboratories weekly influenza positive specimens percent'
FIELD=(PI,PIC,POS)
AMT=r'(?<![\d.])(?P<value>\d{1,2}(?:\.\d+)?)\s*%'
MORTALITY=re.compile(AMT+r'\s*of\s*(?:the\s*)?deaths(?P<span>.{0,177}?)(?:were\s*(?:due to|attributed to)|attributed to)\s*'
       r'(?P<description>p\s*&\s*i\b|pneumonia.{0,72}?)(?=\s*(?:[.;]|this percent|the proportion|$))',re.I|re.S)
KEY=re.compile(r'(?:percentage|proportion)\s*of\s*deaths\s*attributed to\s*pneumonia and in(?:fl|!|\s)+uenza\s*(?:is|was)\s*'+AMT,re.I)
CLINIC=re.compile(r'(?:no\.?\s*of\s*positive\s*specimens|positive specimens)\s*\(\s*%\s*\)'
              r'(?:\s*no\.?\s*of\s*positive\s*specimens\s*\(\s*%\s*\))?\s*[\d,]+\s*\(\s*'+AMT+r'\s*\)',re.I)
SIMPLE=re.compile(r'(?:percentage of )?respiratory specimens testing positive for in(?:fl|!|\s)+uenza at clinical laboratories '
           r'(?:(?:is|was)|(?:increased|decreased|changed) from [\d.]+% last week to) '+AMT,re.I)
CAVEAT=re.compile(r'covid|co[vw]id|(?:^|\W)pic\b|sars-cov',re.I)


def mortality(body):
    for m in MORTALITY.finditer(body):
        description=m['description'].lower()
        if CAVEAT.search(description):yield PIC,m
        elif re.fullmatch(r'p\s*&\s*i|pneumonia and in(?:fl|!|\s)+uenza(?:\s*\(p&i\))?',description):
            yield PI,m
    for m in KEY.finditer(body):yield PI,m


def observations(d):
    body=d['body']
    assert signature(body)==d['content']
    rows=list(mortality(body))
    for m in SIMPLE.finditer(body):rows.append((POS,m))
    for m in CLINIC.finditer(body):
        context=body[max(0,m.start()-650):m.start()]
        labs=re.findall(r'(?:clinical|public health)\s*lab',context.lower())
        if labs and labs[-1].startswith('clinical'):rows.append((POS,m))
    groups=defaultdict(list)
    for name,m in rows:
        lo,hi=m.span()
        assert body[lo:hi]==m.group(0) and hi-lo<=800
        groups[name].append(dict(span=[lo,hi],value=float(m['value']),digest=signature(body[lo:hi])))
    clean={}
    for kind,entries in groups.items():
        # Do not choose among discrepant figures, editions or denominators.
        if len({e['value']for e in entries})>1:continue
        chosen=min(entries,key=lambda r:r['span'])
        if not 0<=chosen['value']<=100:continue
        clean[kind]=chosen
    return clean


def delivered(d,observation,lo,hi):
    start,end=observation['span']
    if not lo<=start<end<=hi:return None
    assert signature(d['body'][start:end])==observation['digest']
    return observation['value']


def metadata():return dict(inputs=sha(MARK),labels=list(FIELD),code=sha(Path(__file__)),seed=SEED)


def build():
    if REPORT.exists():
        assert read(REPORT)['spec']==metadata() and read(REPORT)['sha']==sha(CONTENT)
        return
    tic=monotonic()
    assert not (OUT/'frozen.json').exists()
    data={}
    coverage=defaultdict(Counter)
    for uid,d in archive()['docs'].items():
        if d['stream']!='flu':continue
        if d['issuer']!='CDC':raise AssertionError('unexpected issuer')
        rows=observations(d)
        data[uid]=dict(content=d['content'],available=d['ts'],source=d['url'],measurements=rows)
        year=datetime.fromtimestamp(d['ts'],timezone.utc).year
        coverage[year]['publications']+=1
        for group,v in rows.items():
            assert delivered(d,v,0,len(d['body']))==v['value']
            assert any(delivered(d,v,lo,hi) is not None for lo,hi in d['ranges'])
            coverage[year][group]+=1
    save(CONTENT,gzip.compress(json.dumps(data,sort_keys=True,allow_nan=False).encode(),mtime=0))
    rows=[]
    for year,cnt in sorted(coverage.items()):
        print(utc(),year,cnt['publications'],*(cnt[g]for g in FIELD))
        rows.append(dict(year=year,**{k:cnt[k]for k in ('publications',*FIELD)}))
    publish(REPORT,dict(spec=metadata(),sha=sha(CONTENT),counts=table(REPORT.with_suffix('.csv'),rows),
                  articles=len(data),utc=utc(),seconds=monotonic()-tic))


@lru_cache(None)
def library():
    log=read(REPORT)
    assert log['spec']==metadata()and log['sha']==sha(CONTENT)
    return json.loads(gzip.decompress(CONTENT.read_bytes()))


if __name__=='__main__':build()

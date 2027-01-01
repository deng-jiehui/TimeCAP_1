"""Answer the observed 'federal funds target range change' query from the actual as-issued decision clause."""
from value_boardtext import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,read,utc,sha,digest,publish,
     table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,data,signature,H,editions,INDEX,NY)
import value_boardtext
from fractions import Fraction
import re

WINDOW=OUT/'open_evidence/decisions'
DONE=WINDOW/'complete.json'
NAME='Federal Reserve issues FOMC statement'
NUMBER=r'(?:[0-9]+-)?[0-9]+/[0-9]+|[0-9]+(?:\.[0-9]+)?'
EXTRACT=re.compile(r'\bCommittee decided (?:today )?to (?:keep|maintain|lower|raise) the target range for the federal funds rate\s+(?:by\s+(?:'+NUMBER+r')\s+percentage points?,?\s+)?'
                  r'(?:to|at)\s+('+NUMBER+r')\s+to\s+('+NUMBER+r')\s+percent\b',re.I)
AGE=28*DAY
MULT=100


def exact(amount):
    hz=amount.split('-')
    if not 1<=len(hz)<=2 or not all(v for v in hz):raise ValueError('bad amount')
    return sum(Fraction(v)for v in hz)


def parse(body):
    n=re.sub('[‐‑–−]','-',body)
    m=list(EXTRACT.finditer(n))
    if not m:return None
    if len(m)!=1:raise ValueError('ambiguous target range')
    lo,hi=map(exact,m[0].groups())
    if not 0<=lo<hi<=20:raise ValueError('unusable range')
    return lo,hi,m[0].span()


def values(docs):
    prior=None;seen=0
    for name,doc in sorted(docs.items(),key=lambda x:x[1]['ts']):
        if doc['title']!=NAME:continue
        assert doc['ts']>doc['issued']and doc['ts']>seen
        assert doc['content']==signature(doc['body'])
        seen=doc['ts']
        r=parse(doc['body'])
        if r is None:
            yield dict(status='no rate in statement',id=name,known=seen,issued=doc['issued'],
                      link=doc['url'],source=doc['content'],lo=None,hi=None,delta_bp=None,from_=None,start=None,end=None)
            continue
        lo,hi,(a,b)=r
        prev=None;change=None
        if prior:
            last,was,lower,upper,prev=prior
            assert last<seen and was<doc['issued']
            if lo-lower==hi-upper:change=float(MULT*(lo-lower))
        yield dict(status='published range',id=name,known=seen,issued=doc['issued'],
               link=doc['url'],source=doc['content'],lo=float(lo),hi=float(hi),delta_bp=change,
               from_=prev,start=a,end=b)
        prior=seen,doc['issued'],lo,hi,name


def latest(rows,cut,age=AGE):
    candidates=[d for d in rows if d['known']<cut and d['known']>=cut-age and d['lo']is not None]
    return candidates[-1]if candidates else None


def setup():
    return dict(source=sha(INDEX),decoding=sha(Path(__file__)),store=sha(Path(value_boardtext.__file__)),
             age=AGE,clock=sha(SETUP),seed=SEED,seeds=list(SEEDS),verbatim=False)


def run():
    tic=monotonic();f=DONE.with_suffix('.csv')
    cfg=setup()
    if DONE.exists():
        assert read(DONE)['source']==cfg and read(DONE)['verified']==sha(f)
        return
    docs=editions()
    rows=list(values(docs))
    assert len(rows)>0
    for r in rows:
        cut=r['known']
        assert latest(rows,cut)!=r
        if r['lo']is not None:assert latest(rows,cut+1)==r
    reasons=dict(Counter(r['status']for r in rows))
    changes=[r for r in rows if r['delta_bp']not in (None,0.)]
    assert changes
    publish(DONE,dict(source=cfg,verified=table(f,rows),summary=reasons,
             nonzero=len(changes),last=changes[-1]['id'],utc=utc(),seconds=monotonic()-tic))
    print(utc(),reasons,len(changes),changes[-1]['id'])


if __name__=='__main__':ArgumentParser().parse_args();run()

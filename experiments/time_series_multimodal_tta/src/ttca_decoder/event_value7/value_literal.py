"""Verify every compact field from the displayed text alone, independently of the indexed payload."""
from value_dispatch import (DESK,Path,MARKER,NUMBER,COMPACT,short,OUT,np,read,sha,utc,publish,
             digest,database,library,signature,monotonic,Counter,parse as original)
import value_dispatch
import re

AUDIT=DESK/'literal.json'
FIELD=re.compile(r'(?:^|\. )([^:\n]{1,96}): (-|[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(?=\. |\.?$)',re.I)


def literal(d):
    """Separators are part of the token. This rejects .1 for 0.12346 as well as truncated exponents."""
    if d['origin']!=NUMBER or d['stream']not in COMPACT:return original(d)
    fields=[pair for part in d['body'].removesuffix('.').split('. ') for pair in FIELD.findall(part)]
    names,tokens=zip(*fields) if fields else ((),())
    assert list(names)==d['columns']and len(names)==len(set(names)),(names,d['columns'])
    shown={k:float(x)for k,x in fields if x!='-'}
    for token,x in zip(tokens,d['measurements'],strict=True):
        assert token==('-' if x is None else short(x)),(token,x)
    assert shown==original(d)
    return shown


def spec():
    return dict(extracted=sha(MARKER),parser=sha(Path(value_dispatch.__file__)),code=sha(Path(__file__)))


def require():
    assert read(AUDIT)['spec']==spec()
    return sha(AUDIT)


def certify():
    if AUDIT.exists():
        require()
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    book=database()['docs']
    raw=library()['facts']
    numbers=0
    count=Counter()
    for doc,row in raw.items():
        d=book[doc]
        assert signature(d['body'])==row['text']
        verified=literal(d)
        assert verified==row['fields']
        numbers+=len(verified)
        count[d['stream']]+=1
    assert sum(count.values())==len(raw)
    print(utc(),len(raw),numbers,dict(count))
    publish(AUDIT,dict(spec=spec(),count=len(raw),numbers=numbers,coverage=dict(count),
                  utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':certify()

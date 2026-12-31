"""One append-only as-of catalogue. All policies see identical verified candidate lists."""
from value_data import (OUT,CACHE,TASKS,PARTS,DAY,Path,read,publish,table,sha,np,utc,
                     monotonic,Counter,defaultdict,lru_cache,ArgumentParser,digest)
from value_archive import archive,MARK,signature,admit,allowed,locations,location
from value_sources import save
from value_matrix import CLEAN,VERSION
from value_calendar import BUNDLE as MACRO,RECEIPT as CALENDAR
from value_quality import EXTRA,RECEIPT,audit
from value_brief import brief,overlaps
import value_brief
from bisect import bisect_left
import gzip,json

ROOT=OUT/'catalogue'
RECORD=ROOT/'complete.json'
APPEND=CACHE/'catalogue-v2.json.gz'
FORECAST=('zone','taf','point')


def inputs():
    return dict(previous=sha(MARK),macro=sha(CALENDAR),quality=sha(RECEIPT),point=sha(VERSION),
                formatter=sha(Path(value_brief.__file__)),code=sha(Path(__file__)))


def supplements():
    assert read(VERSION)['file']==sha(CLEAN) and read(CALENDAR)['hash']==sha(MACRO)
    assert read(RECEIPT)['extra']==sha(EXTRA)
    points=json.loads(gzip.decompress(CLEAN.read_bytes()))
    macros=json.loads(gzip.decompress(MACRO.read_bytes()))
    gap=read(EXTRA)
    return points,macros,gap


def visible(r,item):
    """Use publisher validity, document clock and issue location. No examples or task labels here."""
    k=r['cut']
    if not item['ts']<k:return False
    if item['stream']=='point':
        return k-item['ts']<=DAY and allowed(locations(r['task']),location(item))
    if item['stream']=='announced':
        return any(overlaps(r,s) for s in item['spans'])
    return admit(r,item)


class Directory:
    def __init__(self):
        self.points,self.macros,self.gap=supplements()
        self.by_zone=defaultdict(list)
        self.used=set()
        for key,p in self.points.items():
            self.by_zone[p['region']].append((p['ts'],key))
        for items in self.by_zone.values():items.sort()
        self.stories=archive()['docs']
        # Identify questionable publisher exports by the same document-local rule for every user.
        self.excluded={k for k,d in self.stories.items() if d.get('issuer')=='PRESS' and audit(d)[2]==0}

    def additions(self,r):
        if visible(r,self.gap):
            yield self.gap
        for region in sorted(locations(r['task'])):
            chain=self.by_zone[region]
            pos=bisect_left(chain,(r['cut'],''))-1
            if pos<0:continue
            d=self.points[chain[pos][1]]
            if visible(r,d):
                v=brief(r,d)
                if v:yield v
        # Deduplicate repeated advance notices by issuer and validity. Newer known editions take precedence.
        dates=set()
        for issuer in sorted(self.macros.values(),key=lambda d:-d['ts']):
            if not visible(r,issuer):continue
            keep=[]
            for s in issuer['spans']:
                k=issuer['issuer'],s['start'],s['end']
                if k not in dates and overlaps(r,s):
                    dates.add(k)
                    keep.append(s)
            if keep:
                v=brief(r,dict(issuer,spans=keep))
                if v:yield v

    def entries(self,r):
        for key in r['items']:
            d=self.stories[key]
            if key in self.excluded:continue
            assert visible(r,d)
            if d['stream'] in FORECAST:
                v=brief(r,d)
                if v:yield v
            else:
                yield d
        yield from self.additions(r)


def check(r,d):
    assert 0<d['ts']<r['cut'] and d['content']==signature(d['body'])
    if d.get('origin')=='validity':
        assert len(d['ranges'])==1 and 0<len(d['body'])<=1500
        assert [r['start'],r['end']]==d['interval']
        if d['stream'] in ('point','announced','zone'):assert d['explicit']>0
    else:assert admit(r,d)


def run():
    job=inputs()
    if RECORD.exists():
        assert read(RECORD)['spec']==job and sha(APPEND)==read(RECORD)['data']
        return
    start=monotonic()
    assert not (OUT/'frozen.json').exists()
    a=archive()
    bank=Directory()
    extra={};eligible={};coverage=defaultdict(Counter);active=set()
    for uid,r in a['views'].items():
        news=sorted(bank.entries(r),key=lambda x:(-x['ts'],x['uid']))
        unique=set()
        used=[]
        for doc in news:
            k=doc['uid']
            if doc['content'] in unique:continue
            unique.add(doc['content'])
            if k not in active or doc['stream'] in FORECAST:
                check(r,doc)
            if k not in a['docs']:assert extra.setdefault(k,doc)==doc
            used.append(k)
            active.add(k)
        eligible[uid]=used
        kinds={d['stream'] for d in news}
        status=coverage[r['part'],r['task']]
        status.update(kinds)
        status['n']+=1
        status['any']+=int(bool(used))
        status['trimmed']+=len(set(r['items'])&bank.excluded)
        status['coincide']+=sum(d['stream']=='announced' for d in news)
        assert len(used)==len(set(used))
    save(APPEND,gzip.compress(json.dumps(dict(extra=extra,parts=eligible),sort_keys=True).encode(),mtime=0))
    measures=['n','any','trimmed','coincide','point','zone','taf','flu','news','announced','discussion']
    items=[dict(stage=s,task=t,**{key:coverage[s,t][key]for key in measures})for s in PARTS for t in TASKS]
    summary=Counter(d['stream']for d in extra.values())
    counts=dict(rows=len(eligible),coverage=sum(bool(v)for v in eligible.values()),extra=len(extra),unique=len(active),
                quarantined=len(bank.excluded),shortened=sum(d.get('truncated',False)for d in extra.values()),
                by_kind=dict(summary))
    assert counts['coverage']==counts['rows']
    publish(RECORD,dict(spec=job,data=sha(APPEND),counts=counts,table=table(ROOT/'coverage.csv',items),
            utc=utc(),seconds=monotonic()-start))
    print(utc(),counts)


@lru_cache(None)
def catalogue():
    mark=read(RECORD)
    assert mark['spec']==inputs() and sha(APPEND)==mark['data']
    pack=json.loads(gzip.decompress(APPEND.read_bytes()))
    old=archive()
    docs={**old['docs'],**pack['extra']}
    views={key:dict(view,items=pack['parts'][key])for key,view in old['views'].items()}
    assert set(pack['parts'])==set(views)
    return dict(views=views,docs=docs,extra=pack['extra'])


if __name__=='__main__':run()

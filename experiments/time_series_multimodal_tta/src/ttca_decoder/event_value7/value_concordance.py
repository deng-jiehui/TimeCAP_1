"""Addressable literal spans in the original publication body, with immutable timing and scope."""
from value_data import (OUT,CACHE,TASKS,SPEC,SETUP,SEED,SEEDS,DAY,Path,read,sha,digest,publish,
    np,training,save_npz,monotonic,utc,ArgumentParser,table,defaultdict,Counter,lru_cache)
from value_validity import prior,informative,STAMP,CLOSE,PHASES,state,origin,PRIMARY,PRIOR
from value_regional import period,before,PHASE1,PHASE2,EFFECTS,CHUNK
from value_speechbank import articles,signature,source,layout,BLOCK,SIGN
from itertools import chain,product
from hashlib import sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import gzip,re,os,json
import value_speechbank,value_validity,value_regional

HERE=OUT/'verbatim'
DOCS=CACHE/'verbatim'
CATALOGUE=HERE/'catalogue.json'
WORDS=re.compile('[a-z0-9]+',re.ASCII)
BREAK=re.compile(r'[.!?;|]+|\n\s*\n')
MAX_WORDS=4


def normalize(text):
    # Keep numbers for exact matching. Never join words across sentence endings or paragraph gaps.
    sentences=(' '.join(WORDS.findall(x))for x in BREAK.split(text.lower()))
    return ' | '.join(x for x in sentences if x)


def parse(phrase):
    x=normalize(phrase.strip())
    if not x or '|'in x or len(x.split())>MAX_WORDS:return None
    return x


def count(body,phrase):
    token=parse(phrase)
    if not token:return 0
    return len(re.findall(r'(?<![a-z0-9])'+re.escape(token)+r'(?![a-z0-9])',body))


def config():
    return dict(code=sha(Path(__file__)),archive=sha(SIGN),reader=sha(Path(value_speechbank.__file__)),
        setup=sha(SETUP),seed=SEED,seeds=list(SEEDS),limit=MAX_WORDS)


def restored():
    d=source()
    keys={str(k):i for i,k in enumerate(d['refs'])}
    assert len(keys)==len(d['refs'])
    texts=[None]*len(keys)
    for uid,cut,doc,ref,body in articles():
        stamp=int(doc['ts'])
        ident=digest([str(ref),doc['content'],stamp,doc['title'],signature(body)])
        i=keys[ident]
        assert stamp==d['time'][i]<cut and signature(body)==d['hashes'][i]
        if texts[i]is not None:continue
        texts[i]=(normalize(doc['title']),normalize(body))
    assert all(t is not None for t in texts)
    return texts


def recover():
    tic=monotonic();DOCS.mkdir(exist_ok=True,parents=True,mode=0o700)
    with (DOCS/'cache.lock').open('a')as f:
        flock(f,LOCK_EX|LOCK_NB)
        if CATALOGUE.exists():
            corpus()
            return
        blob=DOCS/'records.jsonl.gz'
        tmp=DOCS/'records.partial'
        rows=restored()
        if not blob.exists():
            with gzip.GzipFile(str(tmp),mode='wb',compresslevel=2,mtime=0)as g:
                for v in rows:g.write((json.dumps(v)+'\n').encode())
            os.chmod(tmp,0o600);os.link(tmp,blob);tmp.unlink()
        with gzip.open(blob,'rt')as g:
            for x,y in zip(g,rows,strict=True):assert tuple(json.loads(x))==y
        evidence=source()
        summary=dict(groups=len(rows),empty=sum(not a[1]for a in rows),
            distinct=int(len(set(evidence['hashes']))),tokens=sum(len(a[1].split())for a in rows))
        publish(CATALOGUE,dict(spec=config(),file=sha(blob),summary=summary,
                 utc=utc(),seconds=monotonic()-tic))
        print(utc(),summary,round(monotonic()-tic,2),flush=True)


@lru_cache(1)
def corpus():
    seal=read(CATALOGUE);blob=DOCS/'records.jsonl.gz'
    assert seal['spec']==config()and seal['file']==sha(blob)
    with gzip.open(blob,'rt')as g:rows=[tuple(json.loads(r))for r in g]
    assert len(rows)==seal['summary']['groups']==len(source()['refs'])
    return rows


def reduce_group(ids,stamps,hashes,refs):
    # Reissued copies count at most once at any one cutoff, regardless of publisher.
    seen=set();ordered=[]
    for j in sorted(set(ids),key=lambda j:(-stamps[j],refs[j])):
        if hashes[j] in seen:continue
        ordered.append(j);seen.add(hashes[j])
    return tuple(ordered)


@lru_cache(7)
def windows(t):
    d=source();a=[]
    for cutoff,m in zip(value_speechbank.data(t)['times'],layout(t),strict=True):
        assert (d['time'][m]<cutoff).all()
        ids=reduce_group(m,d['time'],d['hashes'],d['refs'])
        a.append(ids)
    return a


if __name__=='__main__':
    ArgumentParser().parse_args()
    recover()

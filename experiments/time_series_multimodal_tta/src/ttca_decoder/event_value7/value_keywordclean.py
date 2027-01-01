"""Normalize the frozen replies before retrieval, without rerunning any LLM prompt."""
from value_searchrevision import (LEDGER as RAW,KEYWORD,MISTAKE,UPDATE,UNCHANGED,DIR,READY,TASKS,
    RUNS,SEED,SEEDS,ArgumentParser,utc,monotonic,Counter,Path,read,sha,publish,table,final as original,
    decode,embed,retrieve_all,lru_cache)
import value_searchrevision
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LEDGER=DIR/'queries.json'
SECOND='normalized'
BAG='_bag'
EXCLUDE=ENGLISH_STOP_WORDS|{'search','investigate','look','seek','find','check'}


def compress(query):
    words=query.split()
    keep=[v for v in words if v.lower()not in EXCLUDE]
    return ' '.join(keep) if len(keep)>=3 else query


def normalize(r,parent):
    if r['status']!=READY or r['action']==UNCHANGED:return r
    tokens=r['query'].split()
    prefixed=len(tokens)>1 and tokens[0].lower()==UNCHANGED.lower()
    if prefixed:tokens=tokens[1:]
    valid,words=decode(' '.join(tokens))
    if not 3<=len(tokens)<=10 or valid!=READY:
        return r|dict(query=parent['query'],status=parent['status'],action='fallback')
    return r|dict(query=words,action='prefix_removed'if prefixed else r['action'])


def clean(rows):
    index={(r['tag'],r['author']):r for r in rows}
    assert len(rows)==len(index)
    out=[];added=[]
    for r in rows:
        a=r['author']
        if a.endswith(KEYWORD):r=normalize(r,index[r['tag'],a[:-len(KEYWORD)]])
        if a in (MISTAKE,UPDATE):
            added.append(r|dict(action='compressed'if r['status']==READY else 'no_topic',
                      author=a+BAG,query=compress(r['query'])))
        out.append(r)
    return out+added


def spec():
    return dict(raw=sha(RAW),seed=SEED,seeds=list(SEEDS),source=sha(Path(value_searchrevision.__file__)),
                script=sha(Path(__file__)),ready=READY,tag=SECOND)


def record():
    tic=monotonic();cfg=spec()
    if LEDGER.exists():assert read(LEDGER)['spec']==cfg;return
    rows={t:clean(q) for t,q in original().items()}
    report=[r for t in TASKS for r in rows[t]]
    publish(LEDGER,dict(spec=cfg,plan=rows,rows=table(LEDGER.with_suffix('.csv'),report),
                        utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(Counter(r['action']for r in report if r['author'].endswith(KEYWORD))))


@lru_cache(1)
def final():
    x=read(LEDGER)
    assert x['spec']==spec() and x['rows']==sha(LEDGER.with_suffix('.csv'))
    return x['plan']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('record','embed',*RUNS))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='record':record()
    elif a.step=='embed':embed(SECOND,final(),a.physical)
    else:retrieve_all(SECOND,a.step,final())

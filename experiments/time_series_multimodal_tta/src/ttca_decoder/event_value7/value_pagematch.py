"""Re-index only already purchased article vocabulary, keeping the original per-page charge."""
from value_pageparts import (LOG,STORE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,np,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,archive,signature,PRESS,MANIFEST,
    SUBJECT,originals,stream,write,items,norm,BILL)
from value_speechbank import TOKEN,SIGN,source
from value_articlelens import vocabulary,roles,uncommon,market,MARK,trade,JOINT,IDF,TWO,ANY,PUBLISHED
from value_articleunits import load,files,readback
from value_incrementbook import write_file
import value_pageparts,value_articleunits,value_articlelens,re

BOUNDARY='split_units'
PRIMARY='verified_text'
BRIEF='metadata'
DIRECT='first_party'
DISTINCT='unique_items'
BOTH='attributed'
LOCAL='same_sentence'
SPURIOUS='separate_only'
REMOVED='no_page'
CHANNELS=(BOUNDARY,PRIMARY,BRIEF,DIRECT,DISTINCT,BOTH,LOCAL,SPURIOUS,REMOVED)
VIEWS=(JOINT,IDF)
READY=LOG/'tokens.json'
MEMORY=STORE/'tokens.npz'
BREAK=re.compile(r'[!?;]|\.(?:\s+|(?=[A-Z]))')
LIMIT=12


def configuration():
    return dict(algorithm=sha(Path(__file__)),pages=sha(BILL),index=sha(SIGN),seed=SEED,
            topics=sha(trade.DONE),subjects=sha(MARK),terms=vocabulary(),raw=sha(files(PUBLISHED)[0]),
            views=list(CHANNELS),roles=list(VIEWS),distance=LIMIT,segment=BREAK.pattern,
            code=[sha(Path(a.__file__))for a in (value_pageparts,value_articlelens,value_articleunits)])


def requests():
    # Addresses only. Selecting a query cannot depend on archive hits at the decision.
    by_task={};expressions=[];lookup={}
    for t in TASKS:
        terms=market(t)[1];by_task[t]={}
        for k,which in [(JOINT,roles(t)),(IDF,uncommon(t))]:
            addresses=[]
            for words,j in zip(terms,which,strict=True):
                z=tuple([words[j],*sorted(w for w in words if w!=words[j])])if j>=0 else ()
                if z not in lookup:
                    lookup[z]=len(expressions);expressions.append(z)
                addresses.append(lookup[z])
            by_task[t][k]=addresses
    return expressions,by_task


def index(expressions):
    # The postings refer to hypotheses only; each story gets its own list of satisfied predicates.
    lookup=defaultdict(list)
    for j,v in enumerate(expressions):
        if not v:continue
        for term in v[1:]:lookup[v[0]].append((term,j))
    return lookup


def links(text,lookup,near=False):
    group=set();close=set()
    if not text:return group,close
    if not near:
        w=set(TOKEN.findall(text.lower()))
        for head in w:
            for term,j in lookup.get(head,()):
                if term in w:group.add(j)
        return group,close
    all_terms=set()
    for phrase in BREAK.split(text):
        w=TOKEN.findall(phrase.lower())
        all_terms.update(w)
        for i,term in enumerate(w):
            if term in lookup:
                nearby=set(w[max(i-LIMIT,0):i+LIMIT+1])
                for v,j in lookup[term]:
                    if v in nearby:close.add(j)
    for head in all_terms:
        for v,j in lookup.get(head,()):
            if v in all_terms:group.add(j)
    assert close<=group
    return group,close


def coverage(row,lookup):
    # Titles of linked items belong to their own story, never to the parent.
    valid=row['verified'];head=row['heading'];abstract=head+'. '+row['desc']
    brief,_=links(abstract,lookup)
    main,short=links(row['text'],lookup,valid)
    body=main if valid else set()
    first,near=links(head+'. '+row['text'],lookup,True)if valid else links(abstract,lookup,True)
    distinct=body.copy();total=main.copy();joined=first.copy()
    for item in row['items']:
        hit,close=links(item['heading']+'. '+item['text'],lookup,item['first'])
        total|=hit
        if item['first']:
            distinct|=hit;joined|=hit;near|=close
    assert distinct<=total and body<=distinct and near<=joined
    return {BOUNDARY:total,PRIMARY:body,BRIEF:brief,DIRECT:first,DISTINCT:distinct,BOTH:joined,LOCAL:near}


def prepare():
    tic=monotonic();cfg=configuration()
    if not READY.exists():
        expressions,by_task=requests();lookup=index(expressions)
        x=source();left=np.flatnonzero(x['channel']==SUBJECT)
        mapping={str(x['raw'][i]):j for j,i in enumerate(left)}
        assert len(mapping)==len(left)==read(BILL)['counts']['pages']
        matrices={k:np.zeros((len(left),len(expressions)),bool)for k in CHANNELS}
        seen=set()
        for n,row in enumerate(items(),1):
            j=mapping[row['uid']]
            assert j not in seen;seen.add(j)
            assert x['time'][left[j]]==row['stamp']and x['hashes'][left[j]]==row['signature']
            for key,v in coverage(row,lookup).items():
                if v:matrices[key][j,sorted(v)]=True
            if n%2500==0:print(utc(),n,round(monotonic()-tic,3),flush=True)
        assert len(mapping)==len(seen)
        # Reconstruct each old word test from the original sparse postings.
        cols=x['col']
        target=sorted({w for q in expressions for w in q})
        freq=x['body'][left][:,[cols.get(w,0)for w in target]].toarray()>0
        s={w:col if w in cols else np.zeros(len(left),bool)for w,col in zip(target,freq.T)}
        old=np.zeros_like(matrices[BOTH])
        for i,words in enumerate(expressions):
            if len(words)>=2:old[:,i]=s[words[0]]&np.logical_or.reduce([s[k]for k in words[1:]])
        assert not np.any(matrices[BOUNDARY]&~old)
        matrices[SPURIOUS]=old&~matrices[BOUNDARY]
        assert not np.any(matrices[SPURIOUS]&matrices[BOUNDARY])
        write_file(MEMORY,dict(order=left,original=old,**matrices))
        publish(READY,dict(cfg=cfg,file=sha(MEMORY),expressions=expressions,by_task=by_task,
           seconds=monotonic()-tic,utc=utc(),sum={k:int(a.sum())for k,a in matrices.items()},old=int(old.sum())))
    r=card()
    print(len(r['expressions']),r['old'],r['sum'])


@lru_cache(1)
def card():
    v=read(READY)
    assert v['cfg']==configuration()and v['file']==sha(MEMORY)
    return v


@lru_cache(1)
def compressed():
    card()
    with np.load(MEMORY,allow_pickle=False)as q:u=dict(q)
    b=readback(PUBLISHED);d=load(PUBLISHED)
    address=np.full(len(source()['time']),-1,int);address[u['order']]=np.arange(len(u['order']))
    capable=address[d['uid']]>=0
    rows=np.flatnonzero(b['provider']==SUBJECT)
    assert np.all(d['first']==b['ptr'][:-1])and np.all(d['end']==b['ptr'][1:])
    assert np.sum(b['count'][rows])==capable.sum()
    ref=address[d['uid'][capable]]
    p=b['count'][rows]
    ptr=np.cumsum(p)-p
    return {b['uid'][j]:q for q,j in enumerate(rows)},{
        k:np.add.reduceat(m[ref],ptr,axis=0,dtype=np.int32)for k,m in u.items()if k!='order'}


def match(t,z,selector,idx,buy):
    search,panels=compressed()
    position=np.array([search.get(u,-1)for u in z['ids']])
    j=np.asarray(card()['by_task'][t][selector],int)[idx]
    assert (len(position),len(j))==buy.shape
    picked=(position>=0)[:,None]&buy
    a,b=np.nonzero(picked)
    values={}
    for k,m in panels.items():
        x=values[k]=np.zeros_like(buy,int)
        x[a,b]=m[position[a],j[b]]
    return values


if __name__=='__main__':prepare()

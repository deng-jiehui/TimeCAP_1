"""Search the known register of reports before paying for a dated observation.
All returns are read in their own units. A related instrument is never a direct answer.
"""
from value_incrementask import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
    TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP,informative,STAMP,
    state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,
    entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,TOL,possible,ENOUGH,weights,amounts,
    HOME,SOURCES,PREPARED,OLDER,NEWER,ROLES,PAST,PRESENT,VIEWS,TRAINED,catalog,pay,pool,past,
    load_signals,target,profile,now,metadata,
    READY,IDLE,FIRST,WORDS,decode,rephrase,merge,verify,request,write,embed,SYSTEM,REVISION,LIMIT,
    receipt,embeddings,signature,query,vi,storage,META,GOAL,trace,funds,take,prices,working,display,
    summarise,show,conditions,submit,settings,parsed,confirm,accepted,rewrite,questions,file,label)
from value_linecredit import ENGLISH_STOP_WORDS
from value_meaningbank import normalize
from value_boundaryask import STEPS
import value_incrementask,value_incrementbook,value_presswriter,re

MATRIX='settled_observations_v1'
RANK=60
AUTOMATIC='price'
STANDARD='question'
CATALOGUE='unfiltered'
AGREEMENT='agreement'
RETRIEVED=SPACE/'retrieval'
SETTLED=RETRIEVED/TRAIN/'report.json'
LABELS=(*STEPS,AUTOMATIC,STANDARD)
NUMBER=r'(?<![\w.])(?:\+/-|[-+])?\d+(?:\.\d+)?%?'
PATTERN=re.compile(NUMBER+r'|[a-z0-9]+')
DROP=ENGLISH_STOP_WORDS-{'last','full','above','below','before','after','next','first','amount'}


def desc(r):
    if r['kind']==NEWER:return r['description']
    return r['issuer']+' '+r['description']


def corpus():
    return sorted({desc(r)for rows in catalog().values()for r in rows}|
       {query(SPEC[t]['question'])for t in TASKS if catalog()[t]})


def config():return dict(file=sha(SOURCES),script=sha(Path(__file__)),model=vi.EMB.name,seed=SEED)


def build(physical):
    assert physical in (0,1)
    # The shared model backend also validates logical 2/3 against physical 0/1 RTX 3090 UUID.
    with storage():vi.ingest(MATRIX,corpus(),physical,config())


@lru_cache(1)
def vectors():
    assert read(receipt(MATRIX))['spec']['training']==config()
    with storage():return vi.check_vectors(corpus(),receipt(MATRIX))


def tokens(s):return [t for t in PATTERN.findall(s.lower())if t not in DROP]


def index(rows):
    documents=[Counter(tokens(r['topic']+' '+r['product']))for r in rows]
    sizes=np.array([sum(r.values())for r in documents])
    base=1.2*(.25+.75*sizes/max(1.,np.mean(sizes)))
    terms=defaultdict(dict)
    for j,doc in enumerate(documents):
        for k,v in doc.items():terms[k][j]=v
    postings={}
    for k,ls in terms.items():
        pos=np.array(list(ls));val=np.array(list(ls.values()))
        idf=np.log((len(rows)+1.)/(len(ls)+.5))
        postings[k]=pos,idf*val*2.2/(val+base[pos])
    return postings


def lexical(postings,text,n):
    score=np.zeros(n)
    for key in dict.fromkeys(tokens(text)):
        if key in postings:
            j,v=postings[key];score[j]+=v
    return score


def reciprocal(v):
    # Equal scores receive equal credits. An entirely empty lexical list has no say.
    if not np.ptp(v):return np.zeros(len(v))
    return 1./(RANK+1+np.searchsorted(np.sort(-v),-v))


def codes(rows):
    # Restrict aliases to structured identifiers gleaned from compact issuer names.
    return {tag for r in rows if r['kind']==OLDER for tag in r['issuer'].split()
            if re.fullmatch('[A-Z]{2,7}',tag)}


def symbols(rows):
    pool=codes(rows)
    available={key.lower():np.array([key in r['issuer'].split()for r in rows])for key in sorted(pool)}
    for key in sorted(pool):
        if re.fullmatch('K[A-Z]{3}',key):
            short=key[1:].lower()
            letter=available[key.lower()]
            available[short]=available.get(short,False)|letter
    strikes={u for r in rows for u in tokens(r['issuer'])if u.endswith('%')}
    for key in sorted(strikes):
        available[key]=np.array([key in tokens(r['issuer'])for r in rows])
    return available


def exact(available,text):
    keys=[k for k in dict.fromkeys(tokens(text.replace('±','+/-')))if k in available]
    if not keys:return None
    return np.logical_and.reduce([available[k]for k in keys])


def rank(lex,semantic,price,mask=None):
    assert len(lex)==len(semantic)==len(price)
    total=reciprocal(lex)+reciprocal(semantic)
    eligible=price>0
    if mask is not None:eligible=eligible&mask
    before=np.lexsort((-price,-total))
    valid=before[eligible[before]]
    if not len(valid):return -1,int(before[0]),-1
    chosen=int(valid[0])
    return chosen,int(before[0]),int(np.flatnonzero(before==chosen)[0])


class Engine:
    def __init__(self,t):
        records=catalog()[t]
        self.t=t;self.names=symbols(records)
        self.docs=np.stack([vectors()[signature(desc(r))]for r in records])
        self.postings=index(records);self.memo={}

    def lookup(self,q,encoded):
        if q not in self.memo:
            self.memo[q]=(lexical(self.postings,q,len(self.docs)),
                          self.docs@encoded[signature(query(q))],exact(self.names,q))
        return self.memo[q]

    def search(self,name,q,encoded,price):
        if name==AUTOMATIC:
            j=int(price.argmax())
            return dict(action=AUTOMATIC,status=READY,query='',choice=j if price[j]>0 else -1,
                      top=j,depth=0,similarity=None,lexical=None,named=False)
        if name==STANDARD:
            q=dict(query=SPEC[self.t]['question'],action=STANDARD,status=READY)
            encoded=vectors()
        if q['status']!=READY:
            return dict(**q,choice=-1,top=-1,depth=-1,similarity=None,lexical=None,named=False)
        lex,sem,mask=self.lookup(q['query'],encoded)
        j,k,depth=rank(lex,sem,price,mask)
        return dict(**q,choice=j,top=k,depth=depth,named=mask is not None,
           similarity=None if j<0 else float(sem[j]),lexical=None if j<0 else float(lex[j]))


@lru_cache(4)
def encoded(s):return embeddings(label(s),file(s,'accepted'),questions(s))


def task(t,s):
    enabled,price,_=working(t,s)
    q=questions(s)[t]
    assert [int(i)for i in sorted(q,key=int)]==np.flatnonzero(enabled).tolist()
    return enabled,price,q


def accounts(t):
    d=past(t);z=entrance(t,TRAIN)
    which=d['phase']>0
    idx={str(x):i for i,x in enumerate(d['ids'][which])}
    assert len(idx)==int(which.sum())
    payoffs=prices(t,PRIMARY,True)[1]
    exposure=d['seen'][which]
    return z,idx,payoffs,exposure


def assess(row,i,j,paid,exposure):
    if j<0:return dict(**row,hit=0,active=0,gain=0.,net=0.,direction=0)
    return dict(**row,hit=int(exposure[i,j]),active=int(paid['active'][i,j]),
           gain=float(paid['brier'][i,j]),net=float(paid['net'][i,j]),direction=int(paid['sign'][i,j]))


def opportunities(t):
    enabled,price,q=task(t,TRAIN)
    if not enabled.any():return {}
    z,idx,paid,exposure=accounts(t)
    engine=Engine(t);returned={}
    for pos in np.flatnonzero(enabled):
        ident=str(z['ids'][pos])
        assert conditions(TRAIN)[t][str(pos)]['id']==ident
        if ident not in idx:continue
        i=idx[ident]
        np.testing.assert_allclose(z['p'][:,pos].mean(0),paid['p'][i],rtol=0.,atol=0.)
        outcomes={}
        for arm in LABELS:
            r=engine.search(arm,q[str(pos)].get(arm),encoded(TRAIN),price[pos])
            outcomes[arm]=assess(r,i,r['choice'],paid,exposure)
        returned[str(pos)]=dict(id=ident,i=i,end=int(z['end'][pos]),entries=outcomes)
    return returned


def header():
    return dict(index=sha(receipt(MATRIX)),vector=sha(receipt(label(TRAIN))),source=sha(file(TRAIN,'accepted')),
        history=sha(PREPARED),seed=SEED,seeds=list(SEEDS),components=[sha(Path(m.__file__))for m in
           (value_incrementask,value_incrementbook,value_presswriter)],spec=config(),rank=RANK)


def compact(d):
    return dict(days=len(d),chosen=sum(k['choice']>=0 for k in d),returned=sum(k['hit']for k in d),
         effective=sum(k['active']for k in d),gain=sum(k['gain']for k in d),net=sum(k['net']for k in d),
         fixed=sum(max(k['net'],0.)for k in d),spoiled=sum(max(-k['net'],0.)for k in d),
         exact_top=sum(k['choice']==k['top']and k['top']>=0 for k in d))


def follow():
    tic=monotonic();cfg=header()
    if SETTLED.exists():report();return
    cases={t:opportunities(t)for t in TASKS}
    rows=[dict(task=t,arm=a,**compact([v['entries'][a]for v in g.values()]))
              for t,g in cases.items()if g for a in LABELS]
    publish(SETTLED,dict(spec=cfg,entries=cases,hash=digest(cases),table=table(SETTLED.with_suffix('.csv'),rows),
          seconds=monotonic()-tic,utc=utc()))
    print(utc(),len(rows),sum(map(len,cases.values())),flush=True)


@lru_cache(1)
def report():
    m=read(SETTLED)
    assert m['spec']==header()and m['hash']==digest(m['entries'])and m['table']==sha(SETTLED.with_suffix('.csv'))
    return m['entries']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('embed','feedback'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='embed':build(a.physical)
    else:follow()

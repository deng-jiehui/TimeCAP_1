"""Respect the requested quantity, subject and interval when compiling an open question to an archive record."""
from value_replytopic import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,
    GROUPS,SIGNED,LEVELS,geography,matrix,save_npz,
    district,stations,signals,ticket,CHECK,EXTRA,
    ISSUED,OBSERVED,TAG,ASSET,DERIVATIVE,TURN,LAGS,OFFERS,ABOUT,mark,offer,responses,
       training,stats,vote,SPEC,informative,STAMP,state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,
       CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,
       TOL,possible,ENOUGH,weights,amounts,pay,metadata,write_file,normal,MIN,EPS,RIDGE,control,START,
       TRAIN_WIDTH,STAGES,ROOT_,FIRST_PASS,ALIGNED,PANEL,DATES,prior,combine,subset_,
       eligible,records,packets,valid,centered,batches,enabled,earned,current,
       LOG,names,counts,flags,quantities,measured,
       context,READY,IDLE,FIRST,WORDS,decode,merge,verify,request,SYSTEM,REVISION,LIMIT,trace,submit,
       settings,parsed,confirm,accepted,questions,STOP,RETRY,PREP,DRAFT,PLAN,WORD,FINAL,CHOICES,
       address,headings,index,options,samples,response_,folders,config,topic,question,read_query)
from value_replybank import FUNDLENGTH,HORIZON,HISTORY
from decimal import Decimal
import value_replytopic,value_replyprobe

EMPTY=-1
BAD='invalid'
MISS='unsupported'
UNIQUE='resolved'
NEW='changed'
MULTIPLE='ambiguous'
GAP='partial'
DIRECT='literal'
FORM='rephrased'
TYPED='conjunction'
TERMS=re.compile(r'[a-z]+[a-z0-9]*|\d+(?:\.\d+)?|\.\d+|[%<>+/-]')
FILL=frozenset('what is are was were the a an for at over and of on with during to in between from as by please '
         'find retrieve get show report reports recent data query search record records has have did does value '
         'values measure measured check issued / -'.split())
UNITS=frozenset('inch km percent f mb'.split())
ALIASES={'inches':'inch','degrees':'degree','hours':'hour','hrs':'hour','hr':'hour','h':'hour',
    'minutes':'minute','mins':'minute','min':'minute','miles':'mile','%':'percent','reaches':'reached',
    'reaching':'reached','changes':'change','vs':'versus','observations':'observation',
    'kilometers':'km','kilometres':'km','returns':'return','current':'latest',
    'including':'incl','logarithmic':'log','nikkei':'nk'}
FEATURES=('hit','active','net','brier','numerator','denominator','sign','shift')
MEASURES=('original','proposed','typed')
STATS=PREP/'training.json'


def tokens(text):
    a=text.lower().replace('dewpoint','dew point').replace('logarithm of','log ')
    a=re.sub(r'\b(sgx\s+)?nikkei(?:\s+225)?\s+(?:index\s+)?futures\b','sgx nk futures' if re.search(r'\bsgx\b',a)else 'nk futures',a)
    a=a.replace('wpc qpf','wpc').replace('24-hour','24 hour').replace('60-minute','60 minute')
    def term(token):
        if token[0].isdigit()or token.startswith('.'):return str(Decimal(token).normalize())
        return ALIASES.get(token,token)
    return frozenset(term(v)for v in TERMS.findall(a)if v not in FILL)


def permitted(r):
    # Non-header words that may occur alongside an explicit complete column in the question.
    if r['kind']==ISSUED:return tokens('forecast precipitation outlook contour WPC quantitative QPF NOAA 24 hour next total')
    if r['kind']==TAG:return tokens('NWS local daily day climate weather latest')
    if r['kind']==OBSERVED:return tokens('NWS ASOS hourly weather observation precipitation')
    if r['kind']==ASSET:return tokens(f'last past {FUNDLENGTH} minute fund US')
    if r['kind']==DERIVATIVE:return tokens('SGX NK Nikkei 225 futures latest daily published')
    raise KeyError(r['kind'])


def atoms(r,c):
    obj=tokens(address(r));fact=tokens(c)
    if r['kind']==TAG:obj=frozenset([address(r).lower().split()[0]])
    if r['kind']==OBSERVED:obj=obj-{'asos'}
    if r['kind']==ISSUED:obj=obj-{'wpc'}
    unit=UNITS&fact
    needs=obj|(fact-unit)
    any_=tokens(address(r))|fact|permitted(r)
    if r['kind']==OBSERVED:
        if 'latest'in fact:any_|=tokens('latest')
        if '24'in fact:any_|=tokens('last past 24 hour')
        if 'three'in fact:any_|=tokens('3 hour')
    return needs,any_


@lru_cache(7)
def declarations(t):
    return [atoms(r,c)for r in offer()[t]for c in r['columns']]


def positions(tokens_,rules):
    return [j for j,(must,may)in enumerate(rules)if must<=tokens_<=may]


def choose(rules,claim,query=None):
    before=positions(claim,rules)
    if len(before)>1:return EMPTY,MULTIPLE
    if query is None:
        return (before[0],DIRECT)if before else (EMPTY,MISS)
    after=positions(query,rules)
    if len(after)>1:return EMPTY,MULTIPLE
    if not after:return EMPTY,MISS
    j=after[0];must,may=rules[j]
    # A rewritten query can add supplied units and field spelling, but cannot silently change its subject.
    if before and before[0]!=j or not claim<=may:return EMPTY,NEW
    if not (must-UNITS-{'wpc','asos','log','reported','recorded'})<=claim:return EMPTY,GAP
    return j,FORM if claim!=query else DIRECT


def resolve(t,topic,word=None):
    if topic['status']!=READY:return EMPTY,topic['status']
    p=tokens(topic['query'])
    return choose(declarations(t),p,None if word is None else tokens(word['query']))


def lookup(t,proposals,k):
    z=prior(t,TRAIN)
    if not enabled(t):return np.full(len(z['ids']),EMPTY),[]
    catalog=headings(t)
    q=np.full(len(z['ids']),EMPTY,int)
    log=[]
    for i,r in proposals.items():
        word=None if k!=MEASURES[2]else r[RETRY+WORDS]
        parent=r[FIRST if k==MEASURES[0]else RETRY]
        j,reason=resolve(t,parent,word)
        q[int(i)]=j
        log.append(dict(task=t,i=int(i),arm=k,asked=parent['query'],terms=(word or parent)['query'],
            status=parent['status'],action=(word or parent)['action'],reason=reason,request=j,
            result=catalog[j]if j>=0 else ''))
    return q,log


def realized(hist,index):
    n=len(index)
    assert n==len(hist['hit'])
    ok=index>=0
    x=np.flatnonzero(ok);j=index[ok]
    out={}
    for field in FEATURES:
        v=hist[field]
        h=np.zeros((n,*v.shape[2:]),v.dtype)
        h[x]=v[x,j]
        assert not np.any(h[~ok])
        out[field]=h
    return out


def response_set(t,qs,base):
    z=prior(t,TRAIN);x=samples(quantities(t),1)
    np.testing.assert_array_equal(z['ids'],x['ids'])
    assert set(qs)==set(base)==set(map(str,np.flatnonzero(possible(z))))
    jobs={i:r|base[i]for i,r in qs.items()}
    out={};logs=[]
    for arm in MEASURES:
        q,trace_=lookup(t,jobs,arm)
        d=realized(x,q)
        out[arm]=dict(q=q,**d)
        for r in trace_:
            i=r['i']
            logs.append(r|dict(observed=int(d['hit'][i]),net=float(d['net'][i]),gain=float(d['brier'][i])))
    return out,logs


def manifest():
    return dict(code=sha(Path(__file__)),index=sha(ABOUT),stage=TRAIN,archive=sha(LOG),seeds=list(SEEDS),
          seed=SEED,proposals=sha(folders(TRAIN,FINAL)),parents=[sha(Path(m.__file__))for m in
          (value_replytopic,value_replyprobe)])


def run():
    tic=monotonic()
    if STATS.exists():report();return
    cfg=manifest();a=read_query(TRAIN);base=questions(TRAIN)
    files={};rows=[]
    for t in TASKS:
        if not enabled(t):continue
        f=STATS.parent/'feedback'/(t+'.json');p=f.with_suffix('.npz')
        if not f.exists():
            h,ls=response_set(t,a[t],base[t])
            write_file(p,{k+'_'+c:v for k,r in h.items()for c,v in r.items()})
            publish(f,dict(spec=cfg,file=sha(p),events=ls))
        m=read(f);assert m['spec']==cfg and m['file']==sha(p)
        files[t]=sha(f);rows+=m['events']
        for k in MEASURES:
            g=[r for r in m['events']if r['arm']==k]
            print(t,k,dict(Counter(r['reason']for r in g)),sum(r['observed']for r in g),
                  round(sum(r['net']for r in g),3),round(sum(r['gain']for r in g),4),flush=True)
    publish(STATS,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic,
           rows=table(STATS.with_suffix('.csv'),rows)))


@lru_cache(1)
def report():
    d=read(STATS)
    assert d['spec']==manifest()and d['rows']==sha(STATS.with_suffix('.csv'))
    return d


@lru_cache(8)
def revealed(t):
    if not enabled(t):return {}
    a=report()
    f=STATS.parent/'feedback'/(t+'.json');p=f.with_suffix('.npz')
    assert a['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as z:
        return {k:{c:z[k+'_'+c]for c in ('q',*FEATURES)}for k in MEASURES}


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()

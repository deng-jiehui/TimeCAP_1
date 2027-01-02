"""A shared evaluator learns the incremental value of timely claims over the same fixed probabilities."""
from value_daylookup import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,done_path,PAID,HIDDEN,MOVED)
from value_countertopic import request
from value_casebook import CONTRACT,frequency
from value_index import query
from value_inquiry import fetch
import value_linebook,value_casebook,value_countertopic,value_signalbook,value_index
from value_daydraft import (TASK,BASE,DEPOT,FOUNDATION,LATER,FINAL,GROUPS,EARLY,PROMISE,OFFER,NONE,LENGTH,
    MAXLINE,RULES,portion,locations,info,history,context,generate,interface,invoke,decode,present,finalize,first)
import value_daydraft
from value_daylookup import (FIXED,HIST,DUAL,STATIC,THEME,CLAUSE,WHOLE,ACTS,PRESET,PROPOSE,LIMIT_CHARS,TEST,
    PREFIX,TIME,METHOD,routine,written,programs,protocols,schema,root,file,tag,checkpoint,plan,
    phrases,encode,lookup,highest,batch,summary,search_paths,search_for,returning,search,trace,article,
    assemble,judge_root,scores_file,judge_spec,judge,ratings,dispatch,options)
from value_signalresponse import (pay,amounts,evaluate_actions,forecast_panel,control,fisher,
      weights,price,deliver,strict,posterior,new_prior,seen,collect,empty,freeze,review_calibration,
      BASE as DIAGNOSE,pairs,evaluate,align,save_summary,REPS,BLOCKS,evaluator,training,absent,
      patch,probe,vote,RIDGE,TOL,ENOUGH)
from value_actionloss import condition,EPSILON,REGULARIZATION
from value_backcast import moved
import value_daylookup,value_signalresponse,value_pairs,value_trials,value_factorials as factorial
import value_bench,value_incrementbook,value_actionloss

BLIND='eligible'
UNCERTAIN='proxy'
UNFILTERED='soft'
RAW='unconditional'
STRENGTH=(1.,.5)
VIEWS=(BLIND,UNFILTERED,RAW)
TURN='B'
WARMUP='A'
VALID='C1'
CHECK='C2'
SPLITS=(WARMUP,TURN,VALID,CHECK)
AUDIT=BASE/'experience'
LEDGER=DEPOT/'experience'


def part(k):
    if k in (WARMUP,TURN):return FOUNDATION
    if k in (VALID,CHECK):return LATER
    assert k in (CLOSE,FINAL)
    return k


def offset(t,k):
    if k in SPLITS:
        pos=locations(t,part(k));j=np.searchsorted(pos,dates(t)[k])
        np.testing.assert_equal(pos[j],dates(t)[k])
        return j
    return np.arange(len(info(t,k)['ids']))


def prior(t,k):
    if k in SPLITS:return select(rows(t,TRAIN),dates(t)[k])
    return rows(t,k)


def take(d,j):
    return {k:v[j]for k,v in d.items()}


def merge(*args):
    return {k:np.concatenate([v[k]for v in args],axis=1)for k in args[0]}


def join(*args):
    return {k:np.concatenate([v[k]for v in args])for k in args[0]}


def stack(*args):
    return {k:np.concatenate([v[k]for v in args],axis=1 if k in ('p','pred')else 0)for k in ('p','pred','end','y','times')}


def ratings_(label,t,s,spec=schema):
    # If two authors issue different searches returning the same text, the reader must be identical.
    h=trace(label,t,s,spec)
    p=scores_file(label,s).parent/(t+'.json');payload=read(p)
    scores=ratings(label,t,s)
    n,m=h['match'].shape;c=2*len(SPEC[t]['classes'])+2
    a=np.zeros((n,m,c));keys=np.full((n,m),'',dtype='U64')
    for i,claims in enumerate(scores):
        for j,k in enumerate(h['actions']):
            if k in claims:
                a[i,j]=claims[k]
                keys[i,j]=payload['claims'][i][k]
    hit=h['match']>=0
    np.testing.assert_allclose(a.sum(-1),hit.astype(float),atol=1.e-8)
    assert (a>=0).all()and np.array_equal(keys!='',hit)
    return {k:h[k]for k in ('match','stamp','scans','strength','requests','words')}|dict(rating=a,key=keys)


@lru_cache(49)
def earlier(t,s,label):
    assert s in EARLY
    return ratings_(label,t,s)


def responses(t,k,label):
    return take(earlier(t,part(k),label),offset(t,k))


def collapse(rating,mode):
    assert mode in VIEWS
    n,m,r=rating.shape
    k=r//2-1
    assert 2*k+2==r and k>=2
    support=rating[:,:,:2*k].reshape(n,m,k,2)@np.array(STRENGTH)
    status=rating.argmax(-1)
    hit=rating.sum(-1)>0
    specific=hit&(status<2*k)
    direct=hit if mode==UNFILTERED else specific
    signed=support-support.mean(-1,keepdims=True)
    return np.where(direct[:,:,None],signed,0.),dict(hit=hit,direct=direct,
           incidental=hit&(status==2*k),outside=hit&(status==2*k+1),specific=specific)


def exposure(key):
    # No transcript is counted twice at one date. Each date has unit total mass when covered.
    w=np.zeros(key.shape)
    for i,g in enumerate(key):
        j=np.flatnonzero(g!='')
        if len(j):
            _,z=np.unique(g[j],return_index=True)
            w[i,j[z]]=1./len(z)
    return w


def regress(p,x,w):
    features=condition(p);m=features.shape[1]
    ridge=np.diag([EPSILON]+[REGULARIZATION]*(m-1))
    left=(features.T*w.sum(1))@features+ridge
    cross=features.T@(x*w[...,None]).sum(1)
    return np.linalg.solve(left,cross)


def demean(p,x,ok,b):
    d=x-(condition(p)@b)[:,None]
    return np.where(ok[:,:,None],d,0.)


def scale(p,y,x,w):
    # Single nonnegative slope on the class contrast. No direction can be learned from a later outcome.
    target=np.eye(p.shape[1])[y]-p
    g=(w[...,None]*target[:,None]*x).sum()
    root=(p[:,None]*x).sum(-1)
    h=(w[...,None]*p[:,None]*(x-root[...,None])**2).sum()
    n=np.sum(w.sum(1)>0)
    beta=max(float(g/(h+RIDGE)),0.)if n>=MIN else 0.
    return dict(slope=beta,gradient=float(g),information=float(h),periods=int(n))


def learn(z,h,mode=BLIND):
    p=z['p'].mean(0);x,v=collapse(h['rating'],mode)
    assert np.all(h['stamp']<z['times'][:,None])and len(p)==len(x)
    w=exposure(np.where(v['direct'],h['key'],''))
    b=regress(p,x,w)
    if mode==RAW:b=np.zeros_like(b)
    delta=demean(p,x,v['direct'],b)
    slope=scale(p,z['y'],delta,w)
    return slope|dict(coef=b,mode=mode,end=int(z['end'].max()))


def apply(z,h,model):
    assert int(model['end'])<int(z['times'].min())
    p=z['p'].mean(0)
    assert np.all(h['stamp']<z['times'][:,None])
    x,marks=collapse(h['rating'],model['mode'])
    signal=demean(p,x,marks['direct'],model['coef'])
    v=signal*model['slope']
    delta=v/np.maximum(1.,np.max(abs(v),axis=-1,keepdims=True)/MAXIMUM)
    assert np.max(abs(delta.sum(-1)),initial=0)<1.e-7
    assert not delta[~marks['direct']].any()
    return marks|dict(shift=delta,signal=signal)


def profile(t,k,reader=BLIND):
    assert k in (TURN,VALID,CHECK,CLOSE,FINAL)
    # The date-specific retriever is never used in the fit of the common blind reader.
    take_=SPLITS[:SPLITS.index(k)]if k in SPLITS else SPLITS
    z=stack(*(prior(t,w)for w in take_))
    h=join(*(responses(t,w,PRESET)for w in take_))
    return learn(z,h,reader)


def paid(t,k,records,model):
    assert k in (TURN,VALID,CHECK)
    z=prior(t,k);h=apply(z,records,model)
    return h|pay(z,h['shift'])


def fee(f):
    return {k:f[k]for k in ('sign','active','numerator','denominator')}


def stats(t,names,traces,g,receipt):
    all_=[]
    for i,name in enumerate(names):
        h=dict(task=t,action=name,n=len(g['hit']),offered=int(np.sum(receipt['requests'][:,i]!='')))
        for k in ('hit','direct','incidental','outside','active','net','brier'):
            h[k]=float(g[k][:,i].sum())
        h['slope']=traces['slope'];h['periods']=traces['periods']
        all_.append(h)
    return all_


def setup(label):
    return dict(program=sha(Path(__file__)),label=label,seed=SEED,seeds=list(SEEDS),control=PRESET,
         material=[sha(scores_file(a,FOUNDATION))for a in dict.fromkeys([PRESET,label])],
         arrangement=sha(SEAL),before=WARMUP,later=TURN,minimum=MIN,shrinkage=RIDGE,scale=MAXIMUM,
         strength=list(STRENGTH),classification=sha(Path(value_bench.__file__)),mode=BLIND,
         dependencies=[sha(Path(m.__file__))for m in (value_daylookup,value_incrementbook,value_actionloss)])


def paths(label,t):return AUDIT/label/(t+'.json'),LEDGER/label/(t+'.npz')
def proof(label):return AUDIT/label/'complete.json'


def inspect(label):
    start=monotonic();f=proof(label);cfg=setup(label)
    if not f.exists():
        files={};tables=[]
        for t in TASKS:
            a,b=paths(label,t)
            if not a.exists():
                h=responses(t,TURN,label);mod=profile(t,TURN)
                g=paid(t,TURN,h,mod)
                write_file(b,g)
                r=stats(t,schema(label,FOUNDATION)['labels'],mod,g,h)
                publish(a,dict(cfg=cfg,trace=sha(b),table=r))
            x=read(a)
            assert x['cfg']==cfg and sha(b)==x['trace']
            files[t]=sha(a);tables+=x['table']
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),tables),
                seconds=monotonic()-start,utc=utc()))
    d=read(f)
    assert d['cfg']==cfg and d['table']==sha(f.with_suffix('.csv'))


@lru_cache(14)
def dialog(label,t):
    h=read(proof(label));f,p=paths(label,t)
    assert h['cfg']==setup(label)and h['files'][t]==sha(f)and read(f)['trace']==sha(p)
    with np.load(p,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=(PRESET,PROPOSE))
    inspect(cli.parse_args().action)

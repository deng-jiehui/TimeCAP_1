"""A training question names what to look up. Its two example clauses compete for the same dated text."""
from value_lineask import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (ANGLES,plan,options,SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,
    done_path,PAID,HIDDEN,MOVED)
from value_claimparse import (recovered,AUGMENTED,COLD,EXPAND,STATISTICAL,SEMANTIC)
from value_claimedit import panel as receipt
from value_clippingseed import accept_topic
from value_casebook import CONTRACT,frequency
from value_incrementask import request
from value_index import query
from value_inquiry import fetch
import value_linebook,value_claimparse,value_claimedit,value_casebook,value_countertopic
from value_linememo import PAIR,CARRIED,FOLDS,material,WIDTH,LIMITATION
import value_linememo
from value_lineask import (PEN,AGENDA,RECORD,STAGES,SEARCH_TERMS,IDEA,NONE,ALT,KEEP,ROLES,EXPRESSIONS,
    queries,selected,frame)
from value_signalresponse import (pay,amounts,evaluate_actions,forecast_panel,agenda,control,fisher,
      weights,price,deliver,strict,posterior,new_prior,seen,collect,decode,empty,freeze,review_calibration,
      BASE,pairs,evaluate,align,save_summary,REPS,BLOCKS,evaluator,training,absent,patch,probe,vote,RIDGE,TOL,ENOUGH)
import value_lineask,value_signalresponse,value_pairs,value_trials,value_factorials as factorial

AUTOMATIC='target_pair'
QUOTE='past_quote'
AUTHOR='agent_subject'
PEN_ONLY='target'
AUTO=(AUTOMATIC,SEMANTIC,STATISTICAL)
CHOICES=tuple(EXPRESSIONS)+(AUTHOR,QUOTE,*AUTO)
CELLS=dict(feedback=('blind','blind_agenda','blind_query',FULL),generated=(AUTOMATIC,PEN_ONLY,AUTHOR,FULL))
TAG='collision_descriptions'
LIST=META/(TAG+'.json')
CATALOG=RELEASE/'collisions.json'
RADIUS=180
EXCLUDE='different_order'


def prompt(t,title,clause):
    question=SPEC[t]['question']
    s=''if title==question else ' '+title.strip().strip('.')+'.'
    return query(question+s+' '+clause)


def formulate(r):
    t=r['t'];q=SPEC[t]
    names=[q['classes'][r[k]]for k in ('a','b')]
    pairs={}
    def add(k,title,clauses):
        assert len(clauses)in (0,2)
        pairs[k]=[prompt(t,title,a)for a in clauses]if title and clauses else []
    for k,(topic,pen)in EXPRESSIONS.items():
        add(k,r['subject'][topic],r['questions'][k])
    add(AUTHOR,r['subject'][PAID],names)
    passages={u['label']:u['line']for u in r['context']}
    add(QUOTE,q['question'],[passages[r[j]][:RADIUS]for j in ('a','b')]if passages else [])
    add(AUTOMATIC,q['question'],names)
    for k in (SEMANTIC,STATISTICAL):
        add(k,q['question'],[' '.join(side)for side in r['past'][k]['pair']])
    assert tuple(pairs)==CHOICES
    return pairs


def config():
    return dict(method=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),arms=list(CHOICES),baselines=list(AUTO),
       text=sha(RECORD),rules={k:list(v)for k,v in CELLS.items()},memory=sha(PAIR),
       model=vi.EMB.name,code=[sha(Path(v.__file__))for v in (value_lineask,value_linebook,vi)])


def lexical(t):
    keys={};orders=[]
    for r in queries():
        if r['t']!=t:continue
        g={}
        for k,v in formulate(r).items():
            g[k]=keys.setdefault(tuple(v),len(keys))if v else -1
        orders.append({k:r[k]for k in ('a','b','i','aim')}|dict(indices=g))
    return dict(labels=orders,queries=[list(v)for v in keys])


@lru_cache(1)
def catalog():
    start=monotonic()
    if not CATALOG.exists():
        work={t:lexical(t)for t in TASKS}
        publish(CATALOG,dict(spec=config(),snapshot=digest(work),work=work,utc=utc(),
            seconds=monotonic()-start))
    r=read(CATALOG)
    assert r['spec']==config()and r['snapshot']==digest(r['work'])
    return r['work']


def inventory():
    return sorted({word for v in catalog().values()for pair in v['queries']for word in pair})


def settings():return config()|dict(inputs=sha(CATALOG))


def embed(gpu):
    assert gpu in (0,1)
    with storage():vi.ingest(TAG,inventory(),gpu,settings())


@lru_cache(1)
def dictionary():return fetch(TAG,inventory(),settings())


def request_matrix(t,idx):
    if not len(idx):return np.empty((0,2,1024),np.float32)
    v=dictionary();m=catalog()[t]['queries']
    q=np.stack([[v[vi.signature(k)]for k in m[j]]for j in idx])
    assert q.shape==(len(idx),2,1024)
    np.testing.assert_allclose(np.linalg.norm(q,axis=-1),1.,atol=.001)
    return q


def search(passages,age,Q):
    # Two independent semantic searches. Allow the same paragraph to support neither side.
    # A simultaneous tie goes to the most recently published passage by construction.
    assert np.all((age>0)&(age<=MAXAGE))
    score=(passages@Q.reshape(-1,Q.shape[-1]).T).reshape(len(passages),len(Q),2)
    ranks=score.argmax(axis=0)
    raw=score[ranks,np.arange(len(Q))[:,None],:]
    return ranks,raw


def chapter(t,s,idx,asked):
    n=len(rows(t,s)['ids']);m=len(idx)
    assert asked.shape==(n,m)
    chosen=np.full((n,m,2),-1,np.int32)
    score=np.zeros((n,m,2,2),np.float32)
    costs=np.zeros((n,m),int);unique=np.zeros_like(costs)
    latest=np.zeros_like(costs)
    if len(idx)and np.any(asked):
        x=index()
        stamp=x['issued'][x['owner']]
        p,ii=support(t,s)
        key=x['key']
        ref,v=vectors(s);q=request_matrix(t,idx)
        for i,cut in enumerate(rows(t,s)['times']):
            use=np.flatnonzero(asked[i])
            jj=ii[p[i]:p[i+1]]
            if not len(use)or not len(jj):continue
            code=key[jj]
            # A syndicated excerpt repeated across versions earns a single candidate position.
            _,once=np.unique(code,return_index=True)
            ind=jj[np.sort(once)];pos=ref[key[ind]]
            assert (pos>=0).all()and np.all(np.diff(stamp[ind])<=0)
            ranks,h=search(v[pos],cut-stamp[ind],q[use])
            chosen[i,use]=ind[ranks]
            score[i,use]=h
            costs[i,use]=2*len(ind)
            unique[i,use]=1+(ranks[:,0]!=ranks[:,1]).astype(int)
            latest[i,use]=np.max(stamp[ind[ranks]],axis=1)
    assert not (chosen[~asked]!=-1).any()
    assert np.array_equal(chosen[...,0]>=0,costs>0)
    assert np.array_equal(chosen[...,1]>=0,latest>0)
    assert np.all(latest<rows(t,s)['times'][:,None])
    return dict(chosen=chosen,score=score,scans=costs,stamp=latest,distinct=unique)


def signatures(s):
    return dict(index=sha(PROOF),producer=sha(Path(__file__)),articles=sha(meta(s)),
       concepts=sha(LIST),trace=sha(CATALOG),seed=SEED,seeds=list(SEEDS),stage=s)


def receipt(t):return RELEASE/'answers'/(t+'.json'),FILES/'answers'/(t+'.npz')


CLOSED=RELEASE/'answers'/'complete.json'


def fit():
    cfg=signatures(TRAIN);start=monotonic()
    if not CLOSED.exists():
        files={};stats=[]
        for t in TASKS:
            f,p=receipt(t)
            if not f.exists():
                n=len(rows(t,TRAIN)['times']);m=len(catalog()[t]['queries'])
                rec=chapter(t,TRAIN,list(range(m)),np.ones((n,m),bool))
                write_file(p,rec)
                r=dict(task=t,days=n,questions=m,offers=m*n,hits=int((rec['scans']>0).sum()),
                      same=int((rec['distinct']==1).sum()))
                publish(f,dict(cfg=cfg,table=r,answers=sha(p)))
            d=read(f);assert d['cfg']==cfg and d['answers']==sha(p)
            print(t,d['table'],round(monotonic()-start,2),flush=True)
            files[t]=sha(f);stats.append(d['table'])
        publish(CLOSED,dict(cfg=cfg,files=files,table=table(CLOSED.with_suffix('.csv'),stats),
           seconds=monotonic()-start,utc=utc()))
    r=read(CLOSED);assert r['cfg']==cfg and r['table']==sha(CLOSED.with_suffix('.csv'))


@lru_cache(7)
def stored(t):
    f,p=receipt(t);h=read(CLOSED);d=read(f)
    assert h['cfg']==signatures(TRAIN)and h['files'][t]==sha(f)and d['answers']==sha(p)
    with np.load(p,allow_pickle=False)as g:return dict(g)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('show','embed','fit'))
    cli.add_argument('--physical',type=int,choices=[0,1])
    v=cli.parse_args()
    if v.action=='embed':embed(v.physical)
    elif v.action=='show':print({t:len(r['queries'])for t,r in catalog().items()})
    else:fit()

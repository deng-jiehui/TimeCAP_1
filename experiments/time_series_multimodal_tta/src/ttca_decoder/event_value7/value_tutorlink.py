"""Find exactly one issued report; both fields must be present in the same record."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_turnquery import (span,qualifier,file as matchfile,links,MODES)
from value_subevent import (mark as rights,verify,evidence as restricted,MODES as SUB,PRIOR,KEYS,outcomes,channel,transfer)
from value_turntrade import (TRIAL as parent,directory,apply,rank_options,plan,DEFAULT,RULE,READ,SOURCE)
from value_tutor import (STUDY,METHODS,LINES,RULES,terms,file as drafts,drafted,cfg as promptspec,parse as split)
from value_turntrade import explicit
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
import value_tutor,value_turntrade,value_turnquery,value_precursor

FIXED=('question','nominal','statistical','proven','original')
ALL=(*METHODS,*FIXED)
STOP=set('the of in on and or a by to peak for an from time at hours minutes before after'.split())


def requests(t,s):
    yield from terms(t,s)
    for a,b in pairs(t):
        key=pair(a,b)
        for v in FIXED:
            if v=='original':status,q=questions(t,s)[key][DEFAULT]
            else:status,q='search',SPEC[t]['question']if v=='question'else heading(t,a,b)
            yield dict(pair=key,method=v,status=status,primary=q,check='',raw=q)


def texts(s):
    for t in TASKS:
        for o in report(t,s)[1]:
            yield vectorize(o['text'])
            yield vectorize(describe(o))
        for r in requests(t,s):
            for key in ('primary','check'):
                if r[key]:yield vectorize(r[key])


def tag(s):return 'amended_claims_'+s


def embedded(s):return META/(tag(s)+'.json')


def file(s):return STUDY/s/'index.json'


def params(s):
    return dict(code=sha(Path(__file__)),seed=SEED,author=promptspec(s),drafts=sha(drafts(s)),model=vi.EMB.name)


def tokens(text):return set(re.findall('[a-z]+',text.lower()))-STOP


def exact(q,opts):
    words=tokens(q)
    return np.array([len(words&tokens(o['text']))/max(1,len(tokens(o['text'])))for o in opts])


def top(values,mask):
    if not mask.any():return -1
    return int(np.where(mask,values,-np.inf).argmax())


def compile_(t,s,v):
    x,mask,o=prices(t,s)
    paid=worth(t,s,rule=RULE)
    allowed=mask['allow']&mask['neutral']&~mask['repeat']
    receipt=np.array([r['receipt']for r in o])
    full=np.stack([v[signature(vectorize(describe(r)))]for r in o])
    parts=np.stack([v[signature(vectorize(r['text']))]for r in o])
    output=[]
    for r in requests(t,s):
        has=r['status']=='search';primary=r['primary'];method=r['method']
        if has and method in METHODS:
            verified,meta=qualifier(o,primary)
            verified&=explicit(primary,o)
        else:verified=allowed.copy()
        key=r['pair'];i=key.split('-')
        if has:
            u=v[signature(vectorize(primary))]
            rank=((full@u)+(parts@u)+exact(primary,o))/3.
        else:rank=np.zeros(len(o))
        legal=verified&allowed
        best=top(rank,legal)if has else -1
        semantic=top(rank,allowed)if has else -1
        if method=='statistical':best=top(paid,(paid>0)&allowed)
        if method=='proven':best=top(paid*rank,(paid>0)&allowed)
        if method=='original':
            j=plan(t,s,DEFAULT,BASIC,RULE,SOURCE,'weighted',True)[key]
            best=j if 0<=j<len(o)else -1
        other=-1;auto=-1;near=-1;match=0.
        if best>=0:
            family=(receipt==receipt[best])&(np.arange(len(o))!=best)
            # Baselines get the same secondary field budget, with an unrestricted credit-ranked choice.
            auto=top(x['g'],family&(x['g']>EPS))
            near=top(rank,family)
            if r['check']:
                target=v[signature(vectorize(r['check']))]
                sims=.5*(parts@target+exact(r['check'],o))
                select=top(sims,receipt==receipt[best])
                if select!=best:
                    other=select;match=float(sims[select])
        if method in FIXED:other=auto
        note=dict(**r,choice=best,second=other,auto=auto,near=near,native=semantic,available=int(legal.sum()),
            distance=float(rank[best])if best>=0 else 0.,second_score=match,
            found=describe(o[best])if best>=0 else '',field=o[other]['text']if other>=0 else '',
            duplicate=bool(r['check']and best>=0 and other<0))
        output.append(note)
    return output


def cfg(s):
    assert read(embedded(s))['spec']['training']==params(s)
    return dict(params=params(s),initial=sha(matchfile(s)),vectors=sha(embedded(s)),automatic=list(FIXED),
              tools=[sha(Path(m.__file__))for m in (value_tutor,value_turntrade,value_turnquery,value_precursor)])


def build(s):
    tic=monotonic();f=file(s);config=cfg(s)
    if f.is_file():mapping(s);return
    assert not (OUT/'frozen.json').is_file()
    with closing(sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True))as db:
        v=Vectors(db)
        tasks={t:compile_(t,s,v)for t in TASKS}
    rows=[dict(task=t,**r)for t in TASKS for r in tasks[t]]
    publish(f,dict(cfg=config,tasks=tasks,hash=digest(tasks),table=table(f.with_suffix('.csv'),rows),
         utc=utc(),seconds=monotonic()-tic))
    for method in METHODS:
        data_=[r for r in rows if r['method']==method]
        print(method,len(data_),sum(r['status']=='search'for r in data_),sum(r['choice']>=0 for r in data_),
              sum(r['second']>=0 for r in data_))


@lru_cache(2)
def mapping(s):
    f=file(s);m=read(f)
    assert m['cfg']==cfg(s)and m['hash']==digest(m['tasks'])and m['table']==sha(f.with_suffix('.csv'))
    return m['tasks']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);p.add_argument('op',choices=('embed','link'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args();s=a.stage
    if a.op=='embed':
        # The shared loader checks RTX 3090 and its UUID on physical 0/1 remapped to CUDA 2/3.
        if a.physical is None:print(len(set(texts(s))))
        else:
            with storage():vi.ingest(tag(s),texts(s),a.physical,params(s))
    else:build(s)

"""Make a pair of rival retrieval hypotheses and two independent automatic pairs before feedback."""
from value_claimread import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean,index,window,REGISTRY,FILES,HOME,LABEL,MASKS,ALL,PARTS,postings,
    OFFSETS,csr_matrix,csc_matrix,TOKEN,CLIPS,MAX_TERMS,SUPPORT,FREQUENT,STOP,measure,
    standard,strength,summary,candidates,shortlist,expand,PUBLISHED,readback,side,REGISTER,
    initial_rows,SIGN,source,items,BILL,SUBJECT,ranges,SPACE,STORAGE,INTAKE,FILE,REPORTS,WIRE,RESERVED,
    STRENGTH,RULES,INITIAL,library,local,global_,services,menu,re,key,readings,rooms,retrieve,convert,cold)
import value_claimdesk
from value_clippingstudy import (vectors,storage,vi,META,signature,query,DRAFT_ARM,BASIC,
    AUTO,TRIAL as CARRIED,WIDTH,accept_topic,resolve,setup,cues,title_query,read_signal,sliced,
    DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,unique_orders)
from value_clippingask import ANGLES,header as ask,run,options
from value_clippingtrade import (DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
    CONTROLS,COUNCIL,FRAMES,MARGINAL,EQUAL,FULL,price_data,agenda,appoint)
from value_clippingedit import POLICIES,SINGLE,STAGES_,present,DIRECTION
from value_inquiry import fetch
from value_incrementask import request
import value_clippingstudy,value_clippingtrade,value_clippingedit,value_inquiry,value_incrementask
import value_claimread

from value_clippingask import ROOT as MEMORY
from value_clippingseed import accept_topic
import value_clippingseed,value_clippingask

START=SPACE/'drafts.json'
CATALOG='rival_vocabulary'
EMBEDDINGS=META/(CATALOG+'.json')
DRAFT='rival_terms'
LEDGER=SPACE/'learning.json'
LANGUAGE=('There is one paid search of available reports already issued: local bulletins, primary news, '
    'public statements, dated discussions and, where available, global event records including parties, '
    'actions and words from link paths. No access to future reports, actual outcomes or internet browsing. '
    'You may propose any observable event. A single document can only vote once. It favors the side '
    'with more distinct matching keywords, ties are ignored. A keyword matches literally.')
FORMAT=('Write exactly THREE distinct English keywords favoring the alternative, then | then THREE '
    'favoring the original forecast, all six different. Use single English words separated by spaces. '
    'No numbers, dates, labels, rationale or punctuation except the separator. Choose language plausible '
    'in real reports. You may return STOP alone if neither side is supported by such sources.')
SUPPORTED='rival_bids'


def invert(r):
    return dict(r,a=r['b'],b=r['a'])


@lru_cache(7)
def pairs(t):
    m=plan(t)
    return {i:next(j for j,v in m.items()if v==invert(r))for i,r in m.items()}


def screen(raw):
    x=raw.strip().lower().strip('"`. ')
    if x=='stop':return 'stop',[]
    parts=x.split('|')
    if len(parts)!=2:return 'invalid',[]
    q=[]
    for side_ in parts:
        u=re.split('[, ]+',side_.strip())
        if len(u)!=RESERVED or any(not re.fullmatch('[a-z]{2,32}',w)or w in ('or','and','stop')for w in u):
            return 'invalid',[]
        if not any(w not in STOP for w in u):return 'invalid',[]
        q.append(u)
    if len(set(q[0]+q[1]))!=2*RESERVED:return 'overlap',[]
    return 'ok',q


def instructions(t,r):
    s=SPEC[t];c=s['classes']
    return [s['question'],'Original forecast: '+c[r['b']]+'. Alternative: '+c[r['a']]+'.',
        ANGLES[r['aim']],LANGUAGE]


def corpus():
    words=set()
    for t in TASKS:
        if t in eligible():
            words.update(cues(w)for w in menu(t)['terms'])
            words.update(title_query(setup(t,r))for r in plan(t).values())
    return sorted(words)


def config():
    return dict(procedure=sha(Path(__file__)),seed=SEED,dictionary=sha(REPORTS),drafts=sha(REGISTER),
        trained=sha(SEAL),model=vi.EMB.name,versions=[sha(Path(m.__file__))for m in
                (value_clippingseed,value_clippingask,value_claimread,value_inquiry,value_incrementask)])


def embed(physical):
    assert physical in (0,1)
    with storage():vi.ingest(CATALOG,corpus(),physical,config())


@lru_cache(1)
def embedded():return fetch(CATALOG,corpus(),config())


def ordered(terms,idx):return [str(terms[j])for j in idx]


def pair(left,right):
    a=list(dict.fromkeys(left))[:RESERVED]
    b=[x for x in dict.fromkeys(right)if x not in a][:RESERVED]
    assert len(a)==len(b)==RESERVED
    return [a,b]


def automatic(t):
    v=embedded();d=menu(t);z=train(t);w=d['terms']
    g=np.stack([v[signature(cues(s))]for s in w]).astype(float)
    assert np.allclose(np.linalg.norm(g,axis=1),1.,atol=.01)
    which={};rank={}
    for i,r in plan(t).items():
        q=v[signature(title_query(setup(t,r)))].astype(float)
        which[i]=g@q;rank[i]=strength(d,z,r)
    choices={}
    for i,f in pairs(t).items():
        h=plan(t)[i]['aim']*RESERVED
        def pick_side(score):
            return ordered(w,candidates(score,w)[h:h+RESERVED*2])
        x=which[i]-which[f]
        # Contrast on both sides, using the same vector model, or the same A-period probabilities.
        choices[i]={SEMANTIC:pair(pick_side(x),pick_side(-x)),
                    STATISTICAL:pair(pick_side(rank[i]),pick_side(rank[f]))}
    return choices


def expansion(t,z,r,theme,foil=''):
    d=menu(t)
    if not theme:return []
    return pair(expand(d,z,r,theme,2*RESERVED),
           expand(d,z,invert(r),foil,2*RESERVED)if foil else shortlist(d,z,invert(r),2*RESERVED))


@lru_cache(1)
def original():
    return {(r['t'],r['i']):r for r in initial_rows()}


def proposals():
    jobs={t:{}for t in TASKS}
    for (t,i),r in original().items():
        other=original()[t,pairs(t)[i]]
        them=r['flexible']or '(none)';foil=other['flexible']or '(none)'
        jobs[t][i]={DRAFT:'\n'.join(instructions(t,r)+['Earlier topic for the alternative: '+them,
                   'Earlier topic for the original forecast: '+foil,FORMAT])}
    return jobs


def cfg():
    return dict(module=config(),name=DRAFT,model=REVISION,seed=SEED,temperature=0.,top_p=1.,limit=LIMIT,
                policy=digest(SYSTEM))


@lru_cache(1)
def drafts():
    spec=cfg();f=done_path(MEMORY,DRAFT)
    if not START.exists():
        v=run(DRAFT,spec,proposals)
        rows=[]
        for (t,i),r in original().items():
            q=v[t][i][DRAFT];state,q0=screen(q)
            rows.append(dict(t=t,i=i,**plan(t)[i],topic=r['flexible'],opposite=original()[t,pairs(t)[i]]['flexible'],
                      proposed=q,entrance=state,cold=q0))
        publish(START,dict(spec=spec,raw=sha(f),rows=rows,digest=digest(rows),utc=utc()))
    d=read(START)
    assert d['spec']==spec and d['raw']==sha(f)and d['digest']==digest(d['rows'])
    return d['rows']


def study(t):
    z=train(t);a,b,c,e=partition(z)
    auto=automatic(t)
    rows=[];keys={}
    for d in drafts():
        if d['t']!=t:continue
        q=auto[d['i']].copy()
        q[COLD]=d['cold'];q[EXPAND]=expansion(t,z,d,d['topic'],d['opposite'])
        for v in q.values():keys.setdefault(key(v),len(keys))
        rows.append(d|dict(requests=q))
    benefits=cold(t,z,list(keys))
    assert z['end'][b].max()<z['times'][c].min()
    for d in rows:
        d['past']={k:benefits[keys[key(v)]]for k,v in d['requests'].items()}
        d['through']=int(max(z['end'][b]))
    return rows


def plan_hash():
    return dict(cfg=cfg(),start=sha(START),model=sha(EMBEDDINGS),seed=SEED,seeds=list(SEEDS),regularization=RIDGE,
              keywords=RESERVED,mode=INITIAL,roots=sha(INTAKE),depend=sha(Path(value_clippingstudy.__file__)))


def lessons():
    tic=monotonic();cfg_=plan_hash()
    if not LEDGER.exists():
        files={};rows=[]
        for t in TASKS:
            if t not in eligible():continue
            f=SPACE/(t+'_payoff.json')
            if not f.exists():
                lst=study(t)
                publish(f,dict(cfg=cfg_,lessons=lst))
            x=read(f);assert x['cfg']==cfg_;files[t]=sha(f)
            for d in x['lessons']:
                for label,r in d['past'].items():rows.append(dict(task=t,i=d['i'],method=label,**r))
            print(t,len(rows),round(monotonic()-tic,1),flush=True)
        publish(LEDGER,dict(cfg=cfg_,files=files,table=table(LEDGER.with_suffix('.csv'),rows),
                      seconds=monotonic()-tic,utc=utc()))
    assert read(LEDGER)['cfg']==cfg_


@lru_cache(1)
def history():
    d=read(LEDGER);assert d['cfg']==plan_hash()and d['table']==sha(LEDGER.with_suffix('.csv'))
    out=[]
    for t in TASKS:
        if t in eligible():
            f=SPACE/(t+'_payoff.json');assert sha(f)==d['files'][t]
            out+=read(f)['lessons']
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('embed','prepare','compute','finish','fit'))
    p.add_argument('--physical',type=int,choices=[0,1])
    v=p.parse_args()
    assert (v.physical is not None)==(v.action in ('embed','compute'))
    if v.action=='embed':embed(v.physical)
    elif v.action=='fit':lessons()
    elif v.action=='finish':print(Counter(x['entrance']for x in drafts()))
    else:run(DRAFT,cfg(),proposals,v.physical,v.action=='prepare')

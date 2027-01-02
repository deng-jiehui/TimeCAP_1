"""Compare each initial search against doing nothing and matched lexical and semantic queries on segment B."""
from value_clippingseed import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re
from value_clippingask import (ROOT,BACKEND,BASE,WORD,DRAFT,NEWS,ANGLES,SUGGEST,TERMS,header,subject,names,
    initial,cfg,run,subjects,query_jobs,prompt,drafts,options)
from value_airedwords import (PUBLISHED,TALK,RULES,CHANNELS,readback,checked,csr_matrix,LENGTH)
from value_assimilate import normal
from value_topicunion import PRIMARY,PRIOR
from value_actionloss import condition
import value_clippingask,value_airedwords,value_assimilate,value_actionloss
from value_clippingdesk import (REFERENCE,NAMES,PROVIDERS,MAX_TERMS,SLAB,SUPPORT,FREQUENT,UNIT,REGULAR,STOP,
    READY,desk,shelf,counts,measure,observed,menu,contrast,standard,summary,signals,strength,candidates,
    shortlist,expand,dictionary,normal,condition,data)
import value_clippingdesk
from value_clippingseed import (vectors,storage,vi,META,signature,query,REGISTER,DRAFT_ARM,BASIC,MATCH,
    AUTO,TRIAL,WIDTH,accept_topic,resolve,initial_rows,setup,cues,title_query)
import value_clippingseed,value_inquiry,value_incrementask

SOURCE='clipping_intro'
VECTORS=META/(SOURCE+'.json')
OUTCOME=ROOT/'lessons'
PRIOR_FEEDBACK=OUTCOME/'complete.json'
DRAFTING='as_written'
STATISTICAL='association'
SEMANTIC='semantic'
EXPAND='expanded'
COLD='cold'
TOOLS=(DRAFTING,COLD,EXPAND,SEMANTIC,STATISTICAL)
REG=8
SIZE=32


def terms(t):return dictionary(t)['terms'].tolist()


def corpus():
    words=set()
    for t in TASKS:
        if t not in eligible():continue
        words.update(cues(w)for w in terms(t))
        words.update(title_query(setup(t,r))for r in plan(t).values())
    return sorted(words)


def parameters():
    return dict(procedure=sha(Path(__file__)),seed=SEED,start=sha(SEAL),dictionary=sha(READY),
       trials=sha(REGISTER),model=vi.EMB.name,
       modules=[sha(Path(v.__file__))for v in (value_clippingdesk,value_clippingseed,
           value_contrastbase,value_inquiry,value_incrementask)])


def embed(physical):
    assert physical in (0,1)
    with storage():vi.ingest(SOURCE,corpus(),physical,parameters())


@lru_cache(1)
def embedded():return vectors(SOURCE,corpus(),parameters())


@lru_cache(7)
def semantic(t):
    vec=embedded();d=dictionary(t);w=terms(t)
    g=np.array([vec[signature(cues(s))]for s in w],float)
    assert np.allclose(np.linalg.norm(g,axis=1),1.,atol=.01)
    selected={}
    for i,r in plan(t).items():
        q=vec[signature(title_query(setup(t,r)))].astype(float)
        ix=candidates(g@q,d['terms'])[:MAX_TERMS]
        selected[i]=[w[j]for j in ix]
    return selected


def rows(t):
    d=dictionary(t);z=train(t)
    for r in initial_rows():
        if r['t']!=t:continue
        k=len(r['draft_words'])or WIDTH
        proposal={DRAFTING:r['words'],COLD:r['draft_words'],
           EXPAND:expand(d,z,r,r['flexible'],k)if r['flexible']else [],
           SEMANTIC:semantic(t)[r['i']][:k],STATISTICAL:shortlist(d,z,r)[:k]}
        yield r|dict(requests=proposal)


def sliced(a,idx):
    return {k:v[idx]for k,v in a.items()if k!='words'}


def condition_rate(before,after,deal,note):
    # A channel which is not covering this date has no signal. A zero on an observed
    # channel can provide context when another covered channel mentions the requested topic.
    n=len(before['ids']);nf=len(after['ids'])
    assert before['end'].max()<after['times'].min()
    a=deal['reading'];b=note['reading']
    m,w=a.shape[1:]
    start=np.vstack([before['p'].mean(0),after['p'].mean(0)])
    available=np.concatenate([deal['volume'],note['volume']])
    x,ok=normal(a.reshape(n,m*w),b.reshape(nf,m*w))
    present=ok.reshape(n+nf,m,w)
    q=x.reshape(n+nf,m,w)
    # Control document volume as well as current forecast with only earlier observations.
    t=np.concatenate([deal['raw'],note['raw']])
    y=np.zeros_like(q)
    for j in np.flatnonzero(present.any(axis=(0,1))):
        total=np.log1p(available[:,j])
        mu=total[:n].mean();norm=max(float(total[:n].std()),1.)
        v=np.column_stack((condition(start),(total-mu)/norm))
        p=present[:n,:,j].astype(float)
        b=(v[:n,:,None]*v[:n,None,:]).reshape(n,-1)
        dim=v.shape[1]
        precision=(p.T@b).reshape(m,dim,dim)
        penalty=REG*np.eye(dim);penalty[0,0]=1.e-8
        rhs=(q[:n,:,j]*p).T@v[:n]
        beta=np.linalg.solve(precision+penalty,rhs[...,None])[...,0]
        y[:,:,j]=np.where(present[:,:,j],q[:,:,j]-v@beta.T,0.)
    seen=(t>0).any(-1)
    ok=((t>0)&present).any(-1)
    assert not (ok&~seen).any()
    y[~ok]=0.
    return y,ok,seen,available


def read_signal(before,after,deal,note):
    n=len(before['ids'])
    y,ok,seen,vol=condition_rate(before,after,deal,note)
    d=np.flatnonzero(np.any(y[:n]!=0,axis=(0,1)))
    if not len(d):
        score=np.zeros((*ok[n:].shape,before['p'].shape[-1]))
    else:
        score,_=fisher(before['p'].mean(0),before['y'],y[:,:,d],ok)
    assert not np.any(score[~ok[n:]])
    return dict(shift=score,hit=seen[n:],ready=ok[n:],known=note['raw'].sum(-1),
         scanned=vol[n:].sum(-1),documents=note['documents'].sum(-1),stamp=note['at'].max(-1))


def unique_orders(entries):
    return list(dict.fromkeys(tuple(sorted(x))for r in entries for x in r['requests'].values()))


def lessons(t,z,orders):
    a,b,c,e=partition(z)
    m=observed(desk(z),orders)
    # Freeze a reader fitted to A. B is used only for communicating realized rewards.
    h=select(z,a);u=select(z,b)
    outcome=read_signal(h,u,sliced(m,a),sliced(m,b))
    raw=pay(u,outcome['shift'])
    result_=[]
    for j,terms_ in enumerate(orders):
        aware=outcome['hit'][:,j]
        result_.append(dict(terms=list(terms_),n=len(b),eligible=int(np.sum(outcome['scanned']>0)),
                 visible=int(aware.sum()),mentions=int(outcome['known'][:,j].sum()),
                 active=int(raw['active'][:,j].sum()),gain=float(raw['brier'][:,j].sum()),
                 net=float(raw['net'][:,j].sum())))
    return result_


def details(t):
    u=train(t);items=list(rows(t));orders=unique_orders(items)
    v=lessons(t,u,orders)
    results=[]
    for r in items:
        ref={k:v[orders.index(tuple(sorted(x)))]for k,x in r['requests'].items()}
        results.append(r|dict(past=ref))
    return results


def register():
    return parameters()|dict(embedded=sha(VECTORS),seeds=list(SEEDS),methods=list(TOOLS))


def observe(t=None):
    cfg_=register();start=monotonic();files={}
    if PRIOR_FEEDBACK.exists():
        assert read(PRIOR_FEEDBACK)['spec']==cfg_
        return
    for task in TASKS:
        if task not in eligible()or (t is not None and t!=task):continue
        f=OUTCOME/(task+'.json')
        if not f.exists():
            z=train(task);a,b,c,_=partition(z)
            assert z['end'][b].max()<z['times'][c].min()
            items=details(task)
            publish(f,dict(spec=cfg_,rows=items,through=int(z['end'][b].max()),begin=int(z['times'][c].min())))
        m=read(f)
        assert m['spec']==cfg_ and m['through']<m['begin']
        files[task]=sha(f)
        print(utc(),task,len(m['rows']),round(monotonic()-start,1),flush=True)
    if t is None:
        publish(PRIOR_FEEDBACK,dict(spec=cfg_,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(1)
def prior_feedback():
    v=read(PRIOR_FEEDBACK)
    assert v['spec']==register()
    allrows=[]
    for t in TASKS:
        if t in eligible():
            f=OUTCOME/(t+'.json');assert sha(f)==v['files'][t]
            allrows.extend(read(f)['rows'])
    return allrows


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('embed','fit'))
    p.add_argument('--task',choices=list(TASKS))
    p.add_argument('--physical',type=int,choices=[0,1])
    a=p.parse_args()
    if a.action=='embed':embed(a.physical)
    else:observe(a.task)

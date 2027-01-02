"""Show the actor the dated consequences of its actual drafts, plus available replacement requests."""
from value_incrementsearch import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
    TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP,informative,STAMP,
    state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,
    entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,TOL,possible,ENOUGH,weights,amounts,
    HOME,SOURCES,PREPARED,OLDER,NEWER,ROLES,PAST,PRESENT,VIEWS,TRAINED,catalog,pay,pool,past,
    load_signals,target,profile,now,metadata,
    READY,IDLE,FIRST,WORDS,decode,rephrase,merge,verify,request,write,embed,SYSTEM,REVISION,LIMIT,
    receipt,embeddings,signature,query,vi,storage,META,GOAL,trace,funds,take,prices,working,display,
    summarise,show,conditions,submit,settings,parsed,confirm,accepted,rewrite,questions,file,label,
    STEPS,MATRIX,AUTOMATIC,STANDARD,RETRIEVED,SETTLED,LABELS,Engine,encoded,task,accounts,report)
from value_boundaryask import FACTUAL,HIDDEN,BACKWARD
from value_incrementask import REPHRASE
import value_incrementsearch,value_incrementask

EVOLUTION=SPACE/'revision'
ASSIGNMENTS=(FACTUAL,HIDDEN,BACKWARD)
LEVERS=(0,1)
SIGN={FACTUAL:1,HIDDEN:0,BACKWARD:-1}
DESIGN='before_retrieval'
TREAT=FACTUAL+WORDS
LIMITS=('Reconsider the search. You can spend one lookup. The report catalogue includes measured or '
 'forecast quantities, not all of the open web. Prior drafts can map to unrelated results. '
 'If a proposal will not help beyond the current forecast, abstain or change the proposal. '
 'Use past results relative to not searching. Favor gains in BOTH periods without net errors. '
 'Pay attention to local observations and evidence distinct from what has been used. '
 'Use your own topic and keywords to find one verifiable, applicable measurement. '
 'Include its specific instrument, operator and window. Keep it short. '
 'Output STOP alone to keep the current forecast or 4 to 16 English search words alone.')


def value(r,w,sign):
    def v(k):return np.array([x[k]for x in r])
    size=len(r);returned=sum(x['hit']for x in r)
    assert size and len(w)==size and np.all(w>=0.)
    history=f'{returned} returns in {size} earlier decisions'
    if sign:
        def fmt(x):return ('%+.2f'%(sign*x))if abs(x)>=.005 else '0'
        history+=' | all gain '+fmt(sum(v('gain')))+' net fixes '+fmt(sum(v('net')))
        history+=' | locally weighted gain '+fmt(w@v('gain'))+' net fixes '+fmt(w@v('net'))
    return history


def order(weights_,history,sign):
    return {k:value([r['entries'][k]for r in history],weights_,sign)for k in STEPS}


def lesson(m,mode):
    sign=SIGN[mode]
    lines=[*m['intro'],'Historical returns are after paying for the retrieved signal, relative to '
                   'retaining our forecast. Positive gains reduce probability error. '
                   'Net fixes are errors fixed minus errors introduced. Local weights favor similar prior probabilities. '
                   'STOP keeps all gains equal to zero. Current decision may differ from highest probability '
                   'because rare classes have a different decision threshold.']
    for a in STEPS:
        tag='Draft'if a==FIRST else 'Keywords'
        r=m['earlier'][a];source=r['mapped']
        lines+=['%s "%s" currently points to %s.'%(tag,r['query']or r['status'],source),
                'History for this drafting strategy: '+m['experience'][mode][a]+'.']
    lines+=['Examples of searchable quantities and their past outcomes in two consecutive periods. '
               'Numbers at the end of names denote archive windows.',*show(m['options'],sign),LIMITS]
    return '\n'.join(lines)


def stage(t,s):
    steps,price,candidates=task(t,s)
    if not steps.any():return {}
    enabled,cost,periods=working(t,s,True)
    assert np.array_equal(steps,enabled)
    z=entrance(t,s);meta=catalog()[t]
    records=list(report()[t].values())
    assert records and max(h['end']for h in records)<min(z['times'])
    history=periods[1]
    earlier=history['p'][[x['i']for x in records]]
    kernel=weights(z['p'].mean(0),earlier)
    agent=Engine(t);out={}
    for i in np.flatnonzero(steps):
        info=conditions(s)[t][str(i)]
        assert info['id']==z['ids'][i]
        before={}
        for k in STEPS:
            a=agent.search(k,candidates[str(i)][k],encoded(s),cost[i])
            j=a['choice']
            before[k]=dict(**a,mapped=meta[j]['topic']if j>=0 else 'no eligible report')
        choices=display(meta,cost[i])
        out[str(i)]=dict(id=info['id'],cut=info['cut'],last=int(max(past(t)['end'])),
            intro=info['intro'][:-1],earlier=before,options=[summarise(meta,j,periods)for j in choices],
            experience={mode:order(kernel[i],records,SIGN[mode])for mode in ASSIGNMENTS})
    return out


def dest(s,k):return EVOLUTION/s/(str(k)+'.json')


def config(s):
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),history=sha(SETTLED),phase=s,
               subjects=sha(file(s,'accepted')),conditions=sha(file(s,'conditions')),vector=sha(receipt(label(s))),
               code=[sha(Path(v.__file__))for v in (value_incrementask,value_incrementsearch)])


def plan(s):
    f=dest(s,DESIGN);tic=monotonic();cfg=config(s)
    if f.exists():load(s);return
    rows={t:stage(t,s)for t in TASKS}
    assert all(v['last']<v['cut']for x in rows.values()for v in x.values())
    publish(f,dict(spec=cfg,entries=rows,hash=digest(rows),seconds=monotonic()-tic,utc=utc()))
    print(utc(),{t:len(v)for t,v in rows.items()})


@lru_cache(2)
def load(s):
    a=read(dest(s,DESIGN));assert a['spec']==config(s)and a['hash']==digest(a['entries'])
    return a['entries']


def split(full):
    keys,index=request(full)
    assignments={key:i%len(LEVERS)for i,key in enumerate(keys)}
    return [{t:{i:{a:v for a,v in m.items()if assignments[index[t][i][a]]==part}
                for i,m in g.items()}for t,g in full.items()}for part in LEVERS]


@lru_cache(2)
def allocation(s):
    return split({t:{i:{a:lesson(m,a)for a in ASSIGNMENTS}for i,m in g.items()}for t,g in load(s).items()})


def queue(s,k):return rewrite(proposals(s))if k==REPHRASE else allocation(s)[k]


def schema(s,k):return settings(dest(s,DESIGN),queue(s,k),config(s)|dict(phase_id=k))


def response(s,k):return verify(dest(s,k),queue(s,k),schema(s,k))


@lru_cache(2)
def proposals(s):
    pool=[parsed(response(s,k))for k in LEVERS]
    out={}
    for t,g in load(s).items():
        out[t]={}
        for i in g:
            q={a:r for group in pool for a,r in group[t][i].items()}
            assert len(q)==sum(len(group[t][i])for group in pool)and set(q)==set(ASSIGNMENTS)
            out[t][i]={a:q[a]for a in ASSIGNMENTS}
    return out


def generate(s,k,physical):
    assert k in (*LEVERS,REPHRASE)
    submit(dest(s,k),schema(s,k),queue(s,k),physical,k==1,None if k==REPHRASE else queue(s,1-k))


def prior(s):return [sha(dest(s,k))for k in (DESIGN,*LEVERS,REPHRASE)]


@lru_cache(2)
def updated(s):return accepted(dest(s,'accepted'),prior(s))


def identity(s):return 'incremental_revised_'+s


@lru_cache(2)
def vectors2(s):return embeddings(identity(s),dest(s,'accepted'),updated(s))


def run(s,step,physical):
    if step=='plan':plan(s)
    elif step in ('0','1'):generate(s,int(step),physical)
    elif step==REPHRASE:generate(s,step,physical)
    elif step=='seal':confirm(dest(s,'accepted'),prior(s),merge(proposals(s),response(s,REPHRASE)))
    elif step=='embed':embed(identity(s),dest(s,'accepted'),updated(s),physical)
    else:raise ValueError(step)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=PHASES)
    p.add_argument('step',choices=('plan','0','1',REPHRASE,'seal','embed'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();run(a.phase,a.step,a.physical)

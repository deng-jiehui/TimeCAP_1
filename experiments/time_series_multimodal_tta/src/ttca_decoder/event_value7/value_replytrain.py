"""A second training round using settled opportunity costs and explicit failure feedback before requesting data."""
from value_replymatch import (np,digest,sha,Path,publish,table,OUT,SEED,SEEDS,ArgumentParser,monotonic,
      read,utc,lru_cache,TASKS,TRAIN,CLOSE,PREP,PLAN,DRAFT,WORD,FINAL,RETRY,WORDS,LOG,folders,resolve,
      samples,quantities,combine,prior,enabled,STATS,headings,read_query,options,flags,names,response_,
      revealed,weights,request,settings,verify,submit,confirm,accepted,parsed,merge,possible,MEASURES)
from value_replytopic import diverse,cases,words,DECIDE
from value_incrementevolve import LEVERS,SIGN,ASSIGNMENTS,FACTUAL,HIDDEN,BACKWARD,split
import value_replymatch,value_replytopic,value_incrementevolve

HOME=PREP/'second'
NAMES=6
TRUST=FACTUAL+WORDS
PREFACE=('Historical gains relative to keeping the existing forecast, in two consecutive periods. '
   'Positive gain means less probability loss. Positive net fixes means fewer mistakes. '
   'Expired measurements can be checked even if not used live.')
PROMPT="""Your trial query above has been checked against the archive schema, not today's data.
You may give up or choose a new topic, instrument and quantity based on the evidence from training.
A good query should reduce probability error in both periods and avoid more wrong decisions.
Be cautious if no improvement, small effects or weak connection. The search must earn its place.
Do not guess answers. For an unsupported request, do not change a qualifier just to match it.
Reply STOP to abstain or write one new search using an actual object, a precise field and relevant time.
Use 3 to 16 English words only. No explanations, symbols or made-up data."""


def performance(d,mask):
    return dict(asked=int(mask.sum()),quoted=int((d['q'][mask]>=0).sum()),received=int(d['hit'][mask].sum()),
         net=float(d['net'][mask].sum()),gain=float(d['brier'][mask].sum()))


def format_entry(a,b,sign):
    if sign==0:return 'gain and fixes unknown'
    return 'gain %+.3f, net fixes %+.2f'%(sign*a,sign*b)


def feedback(r,sign):
    earlier=r['history']
    text='On %d previous similar requests, %d could be mapped, %d received a reading, '%(
                earlier['asked'],earlier['quoted'],earlier['received'])
    text+=format_entry(earlier['gain'],earlier['net'],sign)+'.'
    lines=['Your latest proposed question: '+r['text']+'.','Topic check: '+r['mapping']+'.',
           'Search terms: '+r['terms']+'.','Keyword check: '+r['typed']+'.',text,PREFACE]
    for c in r['examples']:
        msg=[format_entry(d['profit'],d['net'],sign)for d in c['old']]
        lines.append(c['label']+' -- '+' then '.join(msg)+'.')
    return '\n'.join([*r['context'],*lines,PROMPT])


def chosen(t,x,p):
    prior_,new=[samples(x,k)for k in (0,1)]
    eligible=np.logical_and(*flags(x))
    a=options(prior_,p);b=options(new,p)
    # Same set, order and engagement statistics for every prompt control.
    scores=np.where(eligible[None],np.sqrt(a*b),0.)
    early=names(t)
    heads=headings(t)
    store=[]
    for row,price in zip(scores,a,strict=True):
        picks=diverse(early,[j for j in np.argsort(-row,kind='stable')if row[j]>0.],NAMES)
        old=diverse(early,[j for j in np.argsort(-price,kind='stable')if price[j]>0. and not eligible[j]],NAMES)
        picks=(picks+old)[:NAMES]
        # Name order, not the winner in the latest period.
        store.append([dict(label=heads[j],old=[response_(h,j)for h in (prior_,new)])for j in sorted(picks)])
    return store


def learning(t):
    if not enabled(t):return {}
    h=quantities(t);qs=read_query(CLOSE)[t]
    ix=samples(h,1)
    trials=revealed(t)[MEASURES[-1]]
    z=prior(t,CLOSE);before=prior(t,TRAIN)
    np.testing.assert_array_equal(ix['ids'],before['ids'])
    positions=np.flatnonzero(possible(before))
    assert np.all(ix['through']<before['times'])
    finish=int(combine(t)['end'].max());assert finish<min(z['times'])
    prices=z['p'].mean(0)
    announced=chosen(t,h,prices)
    overlap=weights(prices,ix['p'][positions])
    n=int(np.ceil(np.sqrt(len(positions))))
    catalog=headings(t)
    out={}
    for i,r in cases(CLOSE)[t].items():
        j=int(i);k=qs[i][RETRY];v=qs[i][RETRY+WORDS]
        def label(q):
            qid,reason=resolve(t,k,q)
            return catalog[qid]if qid>=0 else 'no exact instrument and field ('+reason+')'
        candidates=positions[np.argsort(-overlap[j],kind='stable')[:n]]
        mask=np.zeros(len(ix['ids']),bool);mask[candidates]=True
        out[i]=dict(id=r['id'],through=finish,time=int(z['times'][j]),context=r['intro'],
              examples=announced[j],text=k['query']or k['status'],terms=v['query']or v['status'],
              mapping=label(None),typed=label(v),history=performance(trials,mask),
              memories=[str(q)for q in ix['ids'][mask]])
    return out


def dest(k):return HOME/(str(k)+'.json')


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),experience=sha(STATS),
           measurements=sha(LOG),previous=sha(folders(CLOSE,FINAL)),code=[sha(Path(m.__file__))for m in
           (value_replymatch,value_replytopic,value_incrementevolve)])


def plan():
    tic=monotonic()
    if dest(PLAN).exists():load();return
    src=config();r={t:learning(t)for t in TASKS}
    publish(dest(PLAN),dict(config=src,entries=r,hash=digest(r),utc=utc(),seconds=monotonic()-tic))
    print(utc(),{t:len(g)for t,g in r.items()})


@lru_cache(1)
def load():
    d=read(dest(PLAN))
    assert d['config']==config()and d['hash']==digest(d['entries'])
    return d['entries']


@lru_cache(1)
def prompts():
    return split({t:{i:{k:feedback(r,SIGN[k])for k in ASSIGNMENTS}
           for i,r in g.items()}for t,g in load().items()})


def jobs(k):return words(proposals())if k==WORD else prompts()[k]


def specification(k):return settings(dest(PLAN),jobs(k),config()|dict(instance=k))


def finished(k):return verify(dest(k),jobs(k),specification(k))


def generate(k,physical):
    other=None if k==WORD else jobs(1-k)
    submit(dest(k),specification(k),jobs(k),physical,k==1,other)


@lru_cache(1)
def proposals():
    a=[parsed(finished(k))for k in LEVERS]
    result={}
    for t,g in load().items():
        result[t]={}
        for i in g:
            pool={k:v for q in a for k,v in q[t][i].items()}
            assert sum(len(q[t][i])for q in a)==len(pool)and set(pool)==set(ASSIGNMENTS)
            result[t][i]={k:pool[k]for k in ASSIGNMENTS}
    return result


def history():return dict(config=config(),files=[sha(dest(k))for k in (PLAN,*LEVERS,WORD)])


@lru_cache(1)
def revised():return accepted(dest(FINAL),history())


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=(PLAN,'0','1',WORD,FINAL))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();k=a.step
    if k==PLAN:plan()
    elif k==FINAL:confirm(dest(FINAL),history(),merge(proposals(),finished(WORD)))
    else:generate(WORD if k==WORD else int(k),a.physical)

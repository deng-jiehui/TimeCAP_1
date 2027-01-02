"""Ask once for a topic and then for an independent check, each with its own feedback."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

from value_wirelearn import (LEDGER,learn,memory,first_left,screen,name,groups,auto)
import value_wirelearn,value_crossproposal

ROUND=BASE/'questions'
TOPICS=ROUND/'first.json'
FOLLOW=ROUND/'second.json'
TAG='readings_primary'
CHECK='readings_update'
STEP={TOPIC:TAG,TEXT:CHECK}
GUIDE=('Two columns are the historical partial correlations x100 with forecast errors for '
       'the FIRST outcome vs the second in two disjoint older periods. These figures average '
       'over reporting entities. ? means feedback withheld. Higher readings favored the first '
       'outcome when the sign is positive. Associations need not persist. No present values are shown.')
SELECT=('What one observable external development should we look for? Return a single free English '
        'topic that would distinguish the two outcomes. We can resolve your words to one available '
        'reading. Use the table as evidence but preferably specify a plausible event in your own words. '
        'Write 2 to 16 words only, or STOP if no defensible search.')
FOLLOWUP=('Write a search query for ONE further observable fact likely to confirm or disprove the '
          'interpretation of this reading. Search beyond the first report. Use concrete free English terms '
          'about an observable development, a reporter or an instrument if useful. Do not invent values, '
          'forecasts or dates. Return 2 to 16 words only, or STOP if no further information is justified.')


def prompt(t,r,mode,first=-1,topic=''):
    v=listings(t)
    rows=groups(t,r,first)
    if not rows:return ''
    past=np.array([x['estimate']for x in rows])
    show=display(past*100.,np.ones_like(past,bool),mode)
    lines=intro(t,r)
    if first>=0:
        lines+=['Earlier topic: '+topic+'.',
             'First measurement: '+v['origin'][first]+' | '+v['field'][first]+'.',
             'The table below removes what can be predicted from that measurement and the existing forecast. '
             'It only covers a further report from a different reporting entity. An entity is a station, '
             'instrument or indicator, not necessarily an independent publisher.']
    lines+=[GUIDE]
    lines+=[u['caption']+' / '+' / '.join(show[j])for j,u in enumerate(rows)]
    lines+=[SELECT if first<0 else FOLLOWUP]
    return '\n'.join(lines)


def first_jobs():
    return {t:{i:{k:prompt(t,r,k)for k in LEVELS}for i,r in plan(t).items()}for t in TASKS}


def cfg(step):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
          temperature=0.,top_p=1.,system=digest(SYSTEM),ledger=sha(LEDGER),
          parent=sha(TOPICS)if step==TEXT else '',step=step,levels={k:list(v)for k,v in SCHEME.items()},
          parents=[sha(Path(m.__file__))for m in (value_wirelearn,value_crossproposal,value_casequestions)])


@lru_cache(4)
def launch(step,physical=None,only=False):
    learn()
    f=jobs_path(ROUND,step)
    batch=prepare(ROUND,step,cfg(step),first_jobs if step==TOPIC else second_jobs)
    meta=read(f)
    assert all(s for t in batch.values()for i in t.values()for s in i.values())
    print(utc(),step,meta['size'],meta['distinct'],meta['longest'],flush=True)
    if not only:return write(done_path(ROUND,step),f,batch,cfg(step),physical)


def texts(t):
    a=listings(t)
    return ['Observable condition: '+a['field'][j]+' | '+a['origin'][j]+' | '+a['name'][j]
        for j in range(len(a['field']))]


@lru_cache(2)
def terms(step):
    replies=launch(step)
    out=set()
    for t in TASKS:
        if not plan(t):continue
        out.update(s for ok,s in zip(memory(t)['enough'],texts(t))if ok)
        for entry in replies[t].values():
            for raw in entry.values():
                _,v=clean(raw)
                if v:out.add(query(v,2))
    return sorted(out)


def config(step):
    return cfg(step)|dict(replies=sha(done_path(ROUND,step)),terms=digest(terms(step)),embedding=vi.EMB.name)


def embed(step,physical):
    assert physical in (0,1)
    # Physical 0/1 on ustc -> CUDA_VISIBLE_DEVICES 2/3. Device and UUID checked before loading by vi.
    with storage():vi.ingest(STEP[step],terms(step),physical,config(step))


@lru_cache(2)
def vectors(step):
    path=META/(STEP[step]+'.json')
    assert read(path)['spec']['training']==config(step)
    with storage():return vi.check_vectors(terms(step),path)


@lru_cache(12)
def index(t,step):
    vec=vectors(step);a=memory(t)
    ii=np.flatnonzero(a['enough']);txt=texts(t)
    v=np.stack([vec[signature(txt[j])]for j in ii]).astype(float)
    return ii,v


def rank(t,phrase,first=-1):
    step=TOPIC if first<0 else TEXT
    q=vectors(step)[signature(query(phrase,2))].astype(float)
    j,x=index(t,step)
    valid=first_left(t,int(first))[1]
    s=x@q
    out=np.full(len(valid),-np.inf)
    out[j]=s
    return out,valid


def find(t,phrase,first=-1,limit=None):
    if not phrase:return -1
    s,mask=rank(t,phrase,first)
    if limit is not None:mask=mask&limit
    if not mask.any():return -1
    return int(np.argmax(np.where(mask,s,-np.inf)))


def first_rows():
    q=launch(TOPIC)
    for t in TASKS:
        for i,r in plan(t).items():
            for k in (*LEVELS,STATS):
                if k==STATS:
                    j=auto(t,r);raw='';why='statistic'if j>=0 else 'missing'
                    v=name(listings(t),j)if j>=0 else ''
                else:
                    raw=q[t][i][k];why,v=clean(raw);j=find(t,v)
                yield dict(t=t,slot=int(i),arm=k,**r,raw=raw,topic=v,status=why,first=j,
                        matched=name(listings(t),j)if j>=0 else '')


def second_jobs():
    out={t:{i:{}for i in plan(t)}for t in TASKS}
    for d in topics():
        t=d['t']
        if d['first']<0:continue
        for arm,(a,b) in SCHEME.items():
            if d['arm']!=a:continue
            s=prompt(t,d,b,d['first'],d['topic'])
            if s:out[t][str(d['slot'])][arm]=s
    return out


@lru_cache(2)
def topics(step=TOPIC):
    f=TOPICS if step==TOPIC else FOLLOW
    h=config(step)|dict(vector=sha(META/(STEP[step]+'.json')))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        tic=monotonic()
        rows=list(first_rows()if step==TOPIC else final_rows())
        publish(f,dict(cfg=h,rows=rows,table=table(f.with_suffix('.csv'),rows),digest=digest(rows),
            seconds=monotonic()-tic,utc=utc()))
    x=read(f)
    assert h==x['cfg']and x['table']==sha(f.with_suffix('.csv'))and x['digest']==digest(x['rows'])
    return x['rows']


def final_rows():
    q=launch(TEXT)
    for d in topics():
        t=d['t'];i=str(d['slot']);first=d['first']
        for arm,(a,b)in SCHEME.items():
            if d['arm']!=a:continue
            v=q[t][i]
            raw=v.get(arm,'')
            why,s=clean(raw)if arm in v else ('no_topic'if first<0 else 'no_other','')
            j=find(t,s,first)
            yield d|dict(arm=arm,feedback_topic=a,feedback_search=b,query=s,query_raw=raw,
                   outcome=why,second=j,other=name(listings(t),j)if j>=0 else '')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TOPIC,TEXT))
    p.add_argument('stage',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='prepare':launch(a.step,only=True)
    elif a.stage=='compute':
        assert a.physical is not None
        launch(a.step,a.physical)
    elif a.stage=='embed':embed(a.step,a.physical)
    else:
        s='status'if a.step==TOPIC else 'outcome'
        print(utc(),Counter((r['arm'],r[s])for r in topics(a.step)))

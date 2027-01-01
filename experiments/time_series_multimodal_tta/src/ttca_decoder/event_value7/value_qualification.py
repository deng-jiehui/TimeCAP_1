"""Ask which observed condition could invalidate a tempting reading, using paired cases from early records."""
from value_data import (np,Path,read,sha,digest,monotonic,utc,publish,save_npz,table,ArgumentParser,
   SEED,SEEDS,TASKS,SPEC,OUT,CACHE,DAY,lru_cache,Counter,defaultdict,data,SETUP,
   training,vote,stats,prefix,input_path,limits)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_pricedesk import (SHELF,AREA_,SIGNED,PREVIOUS,CASH,OPTION,ADDED,EARLY,TRAIN,CLOSE,
       PHASES,ALL,catalogue,get,DELIVERY)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_purchases import weights,value,ENOUGH,post_value
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_firmness import origin,PRIOR,PRIMARY
from value_backcast import delivery,absent,moved
from value_reachability import band,possible
import value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate
from value_wager import COST,PAID,setup,prices,joined,utility,frames
from value_seek import (write,request,REVISION,SYSTEM,LIMIT,w)
from value_recipe import verify
from value_topicviews import stemming
from value_speechbank import BLOCK as STOPWORDS
import value_wager,value_seek,value_recipe,value_topicviews
import re,json
from value_briefdesk import (CASES,SUBJECT,GROUND,PROPOSE,SHIFT,NOSCORE,UNTOLD,SIMPLE,WROTE,NUM,PAGES,
           caption,context,first,proposals,cases,show)
from value_fundindex import ASSETS
from itertools import product
import value_briefdesk
from value_marketlink import (TARGET,OPEN,WORDS,OPTIONS,assigned,resolve,SYMBOL)
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
import value_marketlink,value_livebid

from value_measurement import (stamp as orders_done,assigned_orders,base,source,PLAN,CLOUD,MODE,OPTIONAL,
       GENERATED,SAME,BASE as RANK,POOL,FLAT,EARLIER,NEW,FUND,CONTRACT,PRIORITY,SUBJECT_ONLY,REWRITE_ONLY,
       AFFIRMATIVE,AGGREGATE,MEASURE,SHARED,choices,rank)
import value_measurement
from value_waiter import (gather,previous,readout,replay,invoice,CHARGE,SILENT,FORCED,LAGGED,PRIOR_QUERY)
import value_waiter
from value_reconsiderseq import (PATH,VIEW,CHOICE,MATCHED,LEARN,NOFEED,PERMUTE,NONE,GEN,INDIRECT,ORDERED,
         OFFERS,POSITION,alias,address,gains,records,answers)
import value_reconsiderseq
from value_renewseq import (BOTH,CYCLE,UNRESTRICTED,AUTO,CONTROL,EXACT,WITHHOLD,NO_HINT,
              board,lead,first,TRIAL as SHORT,stamp as incomplete,purchase as prior_order)
import value_renewseq
from value_fullreply import (TRIAL as PAID_PRICED,stamp as full_stamp,purchase as renewed,parsed)
from value_cardsheet import (load as sheets,MARK as BULLETINS,WORDS,GUIDANCE,WEATHER,PUBLIC,QUOTE,VX,SPC)
import value_cardsheet,value_fullreply
from value_pricedesk import (summarize,BASE as REDUCTIONS)
from value_recipe import SOURCE
from value_reconsiderseq import normalized
from value_reasons import PROOF
import value_reasons

HOME=AREA_/'verification'
SEEN=HOME/'prompts.json'
WRITTEN=HOME/'questions.json'
COMPILED=HOME/'columns.json'
TRACE='feedback'
FOIL='shuffled'
ZERO='zero'
CONCEPT='literal'
TYPES=(TRACE,FOIL,ZERO,CONCEPT)
COUNT=3
EARLIEST=0
MAX_TOKENS=35
PLAIN=('Write one English search query for a missing fact in the same document that would test the inference. '
   'Use up to three exact field names before a colon, then write the query. Choose the fields yourself. '
   'Do not guess a current value. If nothing else could help, return STOP. No explanation.')
LOOK=('Read the field dictionary. Before trusting this number as evidence for the forecast, check a '
   'specific circumstance under which this number would be misleading or refer to a different outcome. '
   'Target the event definition and the actual forecast interval. ')
BASIC='What is the most useful additional information in this record? '
SUPPORT=('The cases describe two earlier forecasts with similar beliefs and a similar initial measurement but '
   'different results. Look for a missing condition. These examples can be misleading.')


@lru_cache(7)
def documents(t):
    rows=catalogue(t)[0]
    by_key=defaultdict(dict)
    for j,m in enumerate(rows):
        key=(m['family'],m['source'],m['service'],m['title'],m['window'])
        by_key[key].setdefault(m['field'],[]).append(j)
    return {j:g for g in by_key.values()for jj in g.values()for j in jj}


def candidate(t):
    # Include all qualified fields whether or not the author endorsed them.
    if t not in informative():return []
    return sorted({int(i)for r in records()[t].values()for i in r['eligible']}|
                  {r['index']for r in parsed(t)if r['index']>=0})


def columns(t,j):
    m=catalogue(t)[0][j]
    return {k:v[0]for k,v in documents(t)[j].items()if k!=m['field']}


def schema(t,j):
    meta=catalogue(t)[0];m=meta[j]
    context_=SOURCE.get(m['service'],m['timing'])
    return dict(source=m['title'],series=context_,field=alias(m),what=m['quantity'],
          terms={k:meta[v]['quantity']for k,v in columns(t,j).items()})


def group(t,j):
    # No new episode is added until its outcome was available. Only the earlier prefix can instruct the writer.
    z=prices(t);m=catalogue(t)[0][j]
    _,_,book=catalogue(t)
    ids=z['index'];early=(z['block']==EARLIEST)
    idx=joined(t)['ix'][ids]
    x=book['x'][idx,j]
    rows=np.flatnonzero(early&np.isfinite(x))
    if not len(rows):return None
    assert z['settled'][rows].max()<state(t,TRAIN)['times'].min()
    p=z['p'][rows];y=z['truth'][rows];u=x[rows]
    # The adversarial case is an erroneous, confident baseline. A paired correct point is chosen independently.
    v=p.argmax(1)
    error=np.flatnonzero(v!=y);right=np.flatnonzero(v==y)
    if not len(error)or not len(right):return None
    gap=(np.sqrt(p[error,None,:])-np.sqrt(p[right][None,:,:]))**2
    d=gap.sum(2)+abs(u[error,None]-u[right][None,:])/max(EPSILON,u.std())
    d=np.where((y[error,None]!=y[right][None,:])&(v[error,None]==v[right][None,:]),d,np.inf)
    a,b=np.unravel_index(d.argmin(),d.shape)
    if not np.isfinite(d[a,b]):return None
    samples=rows[[error[a],right[b]]]
    return samples,z['truth'][samples],idx[samples],x[samples]


def row_view(t,j,ix):
    m=catalogue(t)[0][j];g=documents(t)[j]
    if m['family']in ADDED:
        d=catalogue(t)[2]['x']
        return {k:d[ix,v[0]]for k,v in g.items()}
    d=sheets(t)[m['product']]
    rows=d['x'][ix]
    a=rows[:,d['fields'].index(m['field'])]
    if not np.isfinite(a).any():return {k:np.nan for k in g}
    if m['summary']=='minimum':point=np.nanargmin(a)
    elif m['summary']=='maximum':point=np.nanargmax(a)
    else:point=np.flatnonzero(np.isfinite(a))[-1]
    return {k:rows[point,d['fields'].index(k)]for k in g}


def example(t,j):
    x=group(t,j)
    if x is None:return []
    sample,y,ix,u=x
    rows=[]
    for i in range(2):
        fields=row_view(t,j,ix[i])
        fields={k:round(float(x),4)for k,x in fields.items()if np.isfinite(x)}
        rows.append(dict(ix=int(ix[i]),episode=int(sample[i]),known_prior=prices(t)['p'][sample[i]].round(3).tolist(),
           outcome=int(y[i]),reading=round(float(u[i]),5),fields=fields))
    return rows


def prompt(t,i,detail,past,method):
    fields=detail['terms']
    desc=[context(t),'Headline: '+detail['source']+'. '+detail['series'],
        'Initial query: '+detail['field']+'. This measures '+detail['what']+'.',
        'Other fields in the same issue:']+[f+' = '+v for f,v in fields.items()]
    if method in (TRACE,FOIL)and past:
        labels=SPEC[t]['classes']
        desc.append(SUPPORT)
        for k,r in enumerate(past):
            data_=past[1-k if method==FOIL else k]
            vals=', '.join(u+' '+str(v)for u,v in data_['fields'].items()if u in fields)
            desc.append('Prior '+str(list(zip(labels,r['known_prior'])))+'. Reading '+str(r['reading'])+
                       '. At one corresponding step: '+vals+'. Actual outcome: '+labels[r['outcome']]+'.')
    desc.extend([BASIC if method==CONCEPT else LOOK,PLAIN])
    return '\n'.join(desc)


def params():
    return dict(code=sha(Path(__file__)),offers=sha(VIEW),selection=sha(MATCHED),archive=sha(SIGNED),
       costs=sha(PAID),segment=EARLIEST,seeds=list(SEEDS),seed=SEED,k=COUNT,terms=list(TYPES),
       parser=sha(Path(value_fullreply.__file__)),sheets=sha(BULLETINS))


def prepare():
    f=SEEN;cfg=params()
    if f.exists():assert read(f)['spec']==cfg;return
    tic=monotonic();plans={};examples={}
    for t in TASKS:
        x={};old={}
        for j in candidate(t):
            if not columns(t,j):continue
            d=schema(t,j);past=example(t,j)
            key=str(j);old[key]=past
            x[key]={q:prompt(t,j,d,past,q)for q in TYPES}
        plans[t]=x;examples[t]=old
        print(t,len(candidate(t)),len(x),sum(bool(v)for v in old.values()))
    publish(f,dict(spec=cfg,plans=plans,examples=examples,utc=utc(),seconds=monotonic()-tic))
    print(utc(),len(request(plans)[0]),'unique prompts')


def jobs():
    a=read(SEEN);assert a['spec']==params()
    return a['plans']


def cfg():
    return dict(offers=sha(SEEN),algorithm=sha(Path(__file__)),model=REVISION,temperature=0.,top_p=1.,
             limit=LIMIT,system=digest(SYSTEM),writer=sha(Path(value_seek.__file__)),seed=SEED,seeds=list(SEEDS))


def parse(raw,terms):
    status,text=w.decode(raw)
    if status!=SYMBOL:return status,[],text
    if text.count(':')!=1:return 'format',[],text
    head,query=text.split(':',1);names=normalized(head).split()
    if not names or len(names)>COUNT or len(set(names))!=len(names):return 'size',[],text
    if any(v not in terms for v in names):return 'field',[],text
    if len(query.split())>MAX_TOKENS or len(query.split())<2:return 'question',[],text
    return status,names,query.strip()


def assemble():
    cfg_=dict(written=sha(WRITTEN),config=cfg());tic=monotonic()
    if COMPILED.exists():assert read(COMPILED)['spec']==cfg_;return
    answers_=verify(WRITTEN,jobs(),cfg())
    rows=[]
    for t,book in answers_.items():
        for j,v in book.items():
            m=int(j)
            for tag,answer in v.items():
                status,keys,keywords=parse(answer,columns(t,m))
                rows.append(dict(task=t,j=m,anchor=alias(catalogue(t)[0][m]),tag=tag,raw=answer,
                             status=status,keys=keys,question=keywords))
    for tag in TYPES:print(tag,dict(Counter(r['status']for r in rows if r['tag']==tag)))
    publish(COMPILED,dict(rows=rows,spec=cfg_,saved=table(COMPILED.with_suffix('.csv'),rows),
               utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def compiled(t):
    d=read(COMPILED)
    assert d['spec']==dict(written=sha(WRITTEN),config=cfg())and sha(COMPILED.with_suffix('.csv'))==d['saved']
    return {(r['j'],r['tag']):r for r in d['rows']if r['task']==t}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('prepare','ask','read'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='ask':
        assert a.physical is not None
        write(WRITTEN,cfg(),jobs(),a.physical)
    else:assemble()

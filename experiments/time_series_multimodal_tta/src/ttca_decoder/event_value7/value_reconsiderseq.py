"""Let the author retry after seeing actual failures, before the calibration block opens."""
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

PATH=AREA_/'retry'
VIEW=PATH/'offer.json'
CHOICE=PATH/'answer.json'
MATCHED=PATH/'address.json'
LEARN='repair'
NOFEED='blank'
PERMUTE='misprice'
NONE='fresh'
GEN=(LEARN,NOFEED,PERMUTE,NONE)
INDIRECT='recall'
ORDERED='catalogue'
OFFERS=8
POSITION=2
FINISH=('Write one precise archive query to improve on NO SEARCH. If none has a credible mechanism, reply '
   'STOP. Otherwise use only one complete search phrase from the index, including source, field, summary and '
   'time range, or write a more specific one if necessary. Output the phrase only. No quotes or commentary.')


def normalized(x):
    return ' '.join(re.findall('[a-z0-9]+',x.lower()))


def alias(m):
    # Include the subject when several publications have the same byline.
    who=m['source']
    if m['service']=='health bulletin history':who+=' '+m['title'].split(' percent')[0]
    unit='minutes'if m['family']in ADDED else 'steps'
    span=str(m['window'])+' '+unit if m['window'] else 'session'
    return ' '.join([who,m['field'],m['summary'],span])


@lru_cache(7)
def lookup(t):
    index={normalized(alias(m)):j for j,m in enumerate(catalogue(t)[0])}
    assert len(index)==len(catalogue(t)[0])
    return index


def address(t,query):
    # A spelling or punctuation variant is OK. Never ignore an instrument or substitution of a statistic.
    return lookup(t).get(normalized(query),-1)


def gains(t):
    g=prices(t)
    assert g['settled'].max()<state(t,CLOSE)['times'].min()
    reward=[]
    for k in (0,1):
        v=g['block']==k
        w=np.ones((1,int(v.sum())))
        gain=value(g['brier'][v],g['net'][v],g['active'][v],w)[0][0]
        reward.append(gain)
    return np.array(reward)


def picklist(t,entry,g):
    scores=np.sqrt(g.prod(0))
    keys=np.flatnonzero(scores>EPSILON)
    # Scores decide eligibility. The order on screen is unrelated to scores.
    meta=catalogue(t)[0]
    ordered=sorted(map(int,keys),key=lambda j:(-scores[j],digest([t,j,SEED])))
    if entry['page']==0:use=ordered[:OFFERS]
    elif entry['page']==1:use=value_briefdesk.unique(ordered,meta,OFFERS,POSITION)
    else:
        # Deliberately expose independent alternatives for counterarguments.
        use=ordered[OFFERS:2*OFFERS]or ordered[:OFFERS]
    return sorted(use,key=lambda j:digest([SEED,t,entry['op'],j]))


def offers(t):
    rows=cases()[t]
    if not rows:return {}
    prior={(r['case'],r['query_type']):r for r in assigned(t)if r['tag']==PROPOSE}
    g=gains(t);out={}
    for q,d in rows.items():
        old=[prior[q,kind]for kind in OPTIONS]
        ids=picklist(t,d,g)
        past=[]
        for r in old:
            h=r['index']
            message=r['action']
            if h>=0:
                message='association not stable'if min(g[:,h])<=EPSILON else 'stable'
            past.append([r['keywords']or 'STOP',message])
        out[q]=dict(eligible=ids,feedback=g[:,ids].T.tolist(),prior=past,a=d['a'],b=d['b'],focus=d['focus'])
    return out


def settings():
    return dict(algorithm=sha(Path(__file__)),traces=sha(TARGET),price=sha(PAID),keys=sha(SIGNED),prefilter=sha(STAMP),
        seed=SEED,seeds=list(SEEDS),cost=CHARGE,support=ENOUGH,variants=list(GEN),maximum=OFFERS)


def build():
    cfg=settings()
    if VIEW.exists():assert read(VIEW)['spec']==cfg;return
    tic=monotonic()
    for t in TASKS:lookup(t)
    items={t:offers(t)for t in TASKS}
    publish(VIEW,dict(spec=cfg,rows=items,utc=utc(),seconds=monotonic()-tic))


def text(t,r,key):
    meta=catalogue(t)[0];labels=SPEC[t]['classes'];v=r['feedback']
    if key==PERMUTE and len(v)>1:
        k=len(v)//2;v=v[k:]+v[:k]
    lines=[context(t),'Leading outcome: '+labels[r['a']]+'. Alternative: '+labels[r['b']]+'.',r['focus']]
    if key!=NONE:
        lines+=['Your earlier topics and search outcomes:']+[a+' ('+b+')'for a,b in r['prior']]
    directed=key!=NOFEED
    lines+=['A different source may help. Drop spurious associations. You may use one indexed observation.']
    if directed:lines+=['The two values score earlier forecast improvements against no search in separate periods. Larger is better.']
    lines+=['Archive index. Search phrase before colon, data description after colon.']
    for i,j in enumerate(r['eligible']):
        m=meta[j]
        entry=alias(m)+': '+m['quantity']+' ('+m['axis']+')'
        if directed:entry+=' [%.3f, %.3f]'%tuple(v[i])
        lines.append(entry)
    return '\n'.join(lines+[FINISH])


@lru_cache(1)
def records():
    x=read(VIEW);assert x['spec']==settings()
    return x['rows']


def jobs():
    return {t:{i:{q:text(t,r,q)for q in GEN}for i,r in rows.items()if r['eligible']}
              for t,rows in records().items()}


def cfg():
    return dict(offers=sha(VIEW),algorithm=sha(Path(__file__)),model=REVISION,temperature=0.,top_p=1.,
             limit=LIMIT,system=digest(SYSTEM),writer=sha(Path(value_seek.__file__)),seed=SEED,seeds=list(SEEDS))


def match():
    spec=dict(config=cfg(),reply=sha(CHOICE))
    if MATCHED.exists():assert read(MATCHED)['spec']==spec;return
    tic=monotonic();a=verify(CHOICE,jobs(),cfg())
    out=[]
    for t,books in records().items():
        for key,r in books.items():
            for tag in GEN:
                status,words=w.decode(a[t][key][tag])if key in a[t]else ('no_offer','')
                j=address(t,words)if status==SYMBOL else -1
                out.append(dict(task=t,case=key,method=tag,a=r['a'],b=r['b'],words=words,index=j,
                        shown=j in r['eligible'],status='unknown'if status==SYMBOL and j<0 else status))
    publish(MATCHED,dict(spec=spec,rows=out,table=table(MATCHED.with_suffix('.csv'),out),
                         utc=utc(),seconds=monotonic()-tic))
    for tag in GEN:
        rows=[r for r in out if r['method']==tag]
        print(tag,dict(Counter(r['status']for r in rows)),len({(r['task'],r['index'])for r in rows if r['index']>=0}))


@lru_cache(7)
def answers(t):
    obj=read(MATCHED);assert obj['spec']==dict(config=cfg(),reply=sha(CHOICE))
    assert obj['table']==sha(MATCHED.with_suffix('.csv'))
    return [r for r in obj['rows']if r['task']==t]


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('prepare','write','match'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='prepare':
        build();print(utc(),len(request(jobs())[0]),'unique prompts')
    elif a.mode=='write':
        assert a.physical is not None
        write(CHOICE,cfg(),jobs(),a.physical)
    else:match()

"""An unchanged answer may be an entire copied index row. Check every included part."""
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

TRIAL='fullreply'
LEDGER=PATH/'addressed'
BILLS=LEDGER/'reports'
LEDGER_FILE=LEDGER/'signature.json'
INITIAL='abbreviated'
SCHEMA='Index or full copied phrase. Any extra words must exactly reproduce the description and printed scores.'


def complete(meta,words,j):
    # Reject a plausible prefix with another product's name, a different metric or a new direction.
    parts=words.split(':')
    if len(parts)!=2:return False
    heading,suffix=parts
    content=suffix.strip()
    content=re.sub(r' \[\d+\.\d{3}, \d+\.\d{3}\]$','',content)
    entry=meta[j];text=entry['quantity']
    return content in (text,text+' ('+entry['axis']+')')


def resolve_record(t,r):
    if r['status']!='unknown':return dict(r,revision='unchanged')
    words=r['words'];idx=address(t,words.split(':')[0])
    if idx<0:return dict(r,revision='unknown_heading')
    if not complete(catalogue(t)[0],words,idx):
        return dict(r,revision='description_mismatch')
    rec=records()[t][r['case']];shown=idx in rec['eligible']
    if '['in words:
        # Scores can only occur as part of an exactly reproduced line shown in this prompt.
        lines=value_reconsiderseq.text(t,rec,r['method']).splitlines()
        if not shown or words not in lines:return dict(r,revision='score_mismatch')
    return dict(r,index=idx,shown=shown,status=SYMBOL,revision='expanded')


def settings():
    return dict(code=sha(Path(__file__)),prior=sha(MATCHED),schema=SCHEMA,book=sha(VIEW),seed=SEED,
          seeds=list(SEEDS),source=sha(SIGNED),decision=sha(Path(value_renewseq.__file__)))


def repair():
    cfg=settings()
    if LEDGER_FILE.exists():assert read(LEDGER_FILE)['spec']==cfg;return
    tic=monotonic();rows=[resolve_record(t,r)for t in TASKS for r in answers(t)]
    for tag in GEN:
        counts=Counter((r['revision'],r['status'])for r in rows if r['method']==tag)
        print(tag,dict(counts))
    publish(LEDGER_FILE,dict(rows=rows,spec=cfg,table=table(LEDGER_FILE.with_suffix('.csv'),rows),
              utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def parsed(t):
    obj=read(LEDGER_FILE)
    assert obj['spec']==settings()and obj['table']==sha(LEDGER_FILE.with_suffix('.csv'))
    return [r for r in obj['rows']if r['task']==t]


def proposals_by_pair(n,m,q,answers_):
    out={k:np.zeros((n,m),bool)for k in (*GEN,CYCLE,BOTH)}
    for r in answers_:
        j=r['index'];k=r['method']
        if j<0:continue
        mask=(q[:,0]==r['a'])&(q[:,1]==r['b'])
        out[k][mask,j]=True
        if k==LEARN:
            out[BOTH][:,j]=True
            out[CYCLE][(q[:,1]==r['a'])&(q[:,0]==r['b']),j]=True
    return out


def pairs(orders,score,ok,meta):
    idx=orders[LEARN];act=idx>=0
    orders[WITHHOLD]=np.where(act,idx,orders[POOL])
    orders[AUTO]=np.where(act,orders[POOL],-1)
    fields={CONTROL:[m['service']for m in meta],EXACT:[m['source']+' '+m['title']for m in meta]}
    for k,column in fields.items():
        field=np.array(column)
        same=field[idx,None]==field[None]
        orders[k]=np.where(act,first(score,ok&same),-1)
    for k in (AUTO,CONTROL,EXACT):np.testing.assert_array_equal(orders[k]>=0,act)
    return orders


def order(t,s,k):
    c=source(t,s,k);score,ok=board(c);q=lead(c)
    previous=prior_order(t,s,k)
    incomplete_set=proposals_by_pair(*score.shape,q,answers(t))
    for arm,selected in incomplete_set.items():
        np.testing.assert_array_equal(previous[arm],first(score,ok&selected))
    authored=proposals_by_pair(*score.shape,q,parsed(t))
    orders={k:first(score,ok&v)for k,v in authored.items()}
    for key in (ORDERED,POOL,NO_HINT):orders[key]=previous[key]
    orders[INITIAL]=previous[LEARN]
    orders[UNRESTRICTED]=first(score,authored[LEARN])
    return pairs(orders,score,ok,c['meta'])


def stamp(s):return LEDGER/s/'placed.json'


def prepare(s):
    tic=monotonic()
    repair()
    cfg=dict(settings(),repair=sha(LEDGER_FILE),prior_trial=sha(snapshot(SHORT,s)),plan=sha(incomplete(s)))
    f=stamp(s)
    if f.exists():assert read(f)['spec']==cfg;return
    packed={};counts=Counter()
    for t in TASKS:
        packed[t]={}
        for k in MODE:
            x=order(t,s,k)
            if t not in informative():assert all((r==-1).all()for r in x.values())
            packed[t][k]={name:r.tolist()for name,r in x.items()}
            if k==CLOUD:counts.update({name:int((r>=0).sum())for name,r in x.items()})
    publish(f,dict(spec=cfg,orders=packed,seconds=monotonic()-tic,utc=utc()))
    print(utc(),dict(counts),flush=True)


def purchase(t,s,k):
    o=read(stamp(s))
    assert o['spec']==dict(settings(),repair=sha(LEDGER_FILE),prior_trial=sha(snapshot(SHORT,s)),plan=sha(incomplete(s)))
    return {l:np.asarray(orders,int)for l,orders in o['orders'][t][k].items()}


def build(t,s):
    out={PRIOR:absent(state(t,s))};rows=[]
    for k in MODE:
        c=source(t,s,k);out[k]=absent(c['z'])
        plan=purchase(t,s,k)
        suite=replay(t,s,c,plan,LEARN,k,rows)
        old=result(SHORT,t,s)
        for original in (ORDERED,POOL,NO_HINT,INITIAL):
            ref=pick(old,k+'_'+(LEARN if original==INITIAL else original))
            for f,u in ref.items():np.testing.assert_allclose(suite[k+'_'+original][f],u,atol=1.e-14)
        out.update(suite)
    invoice(BILLS,t,s,rows)
    return out


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('orders','pay'))
    p.add_argument('stage',choices=PHASES);a=p.parse_args();s=a.stage
    if a.mode=='orders':prepare(s)
    else:
        freeze(TRIAL,s,dict(settings(),signed=sha(stamp(s))),build,False)
        if s==CLOSE:review_calibration(TRIAL)

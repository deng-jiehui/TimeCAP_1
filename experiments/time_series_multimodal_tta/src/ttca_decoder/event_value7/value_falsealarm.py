"""Compare search for a missing condition with search driven by damage caused by the original inquiry."""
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
from value_qualification import (HOME,SEEN,WRITTEN,COMPILED,TRACE,FOIL,ZERO,CONCEPT,TYPES,COUNT,EARLIEST,
               documents,candidate,columns,schema,compiled)
from value_actionloss import condition,control,REGULARIZATION,ZOOM
from value_assimilate import normal,fit_step,shift,RIDGE
import value_qualification
from value_concurrent import (TREE,LEDGER,BOOK,MATCH,DECOY,INSTANCE,RANGE,CROSS,FEATURES,COMMON,TERM,COLLECT,
        BASELINE,DELAYED,FILLED,MODES,passage,together,matrix,explain,design,fisher,clip,read_pairs,keyword,
        item_key,instructions,rank as compete,trial as paired_reader,history as record_fit,quantities,logs)
import value_concurrent
from value_qualification import row_view
from value_conditionalbid import (TRIAL as QUALIFIED,TOKENS,TRUTH,EXECUTE,TIE,FILTER,EXTRA,ALONE,
      ALWAYS,ORIGINAL,CHECKS,PROBES,MACHINE,DIRECT,TWO,SOURCE as ANCHORS,improve,verify as verify_first,revise)
import value_conditionalbid

RISK=HOME/'repair'
MENU=RISK/'examples.json'
ACTION=RISK/'returned.json'
BOUND=RISK/'signed.json'
ACTION_ERROR='damage'
REVERSE='reverse'
UNPAID='prior'
UNLEARNED='before'
OLD='old'
ALTERNATE='old_zero'
CHECKLIST=(ACTION_ERROR,REVERSE,UNPAID,UNLEARNED)
LEADS=(*CHECKLIST,OLD,ALTERNATE)
QUERY=('Use the dictionary to ask for a specific observation that could rule out a misleading inference '
   'from this reading. Choose at most three additional fields from this document. '
   'Return ONLY exact field names separated by spaces, or STOP. No dates, values, punctuation or comments.')


def describe(t,j):
    info=schema(t,j)
    point='Initial search '+info['field']+'. It returns '+info['what']+'.'
    return [context(t),info['source']+'. '+info['series'],point]+[
         k+' = '+v for k,v in info['terms'].items()]


def pair(t,j):
    g=prices(t)
    ok=np.flatnonzero((g['block']==0)&g['active'][:,j])
    if not len(ok):return []
    assert g['settled'][ok].max()<state(t,TRAIN)['times'].min()
    h=g['brier'][ok,j]
    bad=np.flatnonzero(h<-EPSILON)
    useful=np.flatnonzero(h>EPSILON)
    if not len(bad)or not len(useful):return []
    p=g['p'][ok]
    # Pick the worst failure from applying the earlier action, then a nearby success.
    i=bad[np.argmin(h[bad])]
    direction=g['delta'][ok,j]
    same_side=(direction[useful]@direction[i])>EPSILON
    distance=(np.square(np.sqrt(p[useful])-np.sqrt(p[i])).sum(1)
           +(~same_side).astype(float)+2.*(g['truth'][ok[useful]]==g['truth'][ok[i]]))
    k=useful[np.argmin(distance)]
    idx=joined(t)['ix'][g['index']]
    rows=[]
    for a in [i,k]:
        b=ok[a];r=idx[b]
        x=row_view(t,j,r)
        raw={f:round(float(v),3)for f,v in x.items()if np.isfinite(v)}
        adj=moved(p[a],direction[a])
        rows.append(dict(ix=int(r),probability=p[a].round(2).tolist(),after=adj.round(2).tolist(),
          observed=float(catalogue(t)[2]['x'][r,j]),answer=int(g['truth'][b]),feedback=round(float(h[a]),6),
          export=raw))
    return rows


def prompt(t,j,rows,k):
    h=describe(t,j)
    if k!=UNLEARNED:
        request=compiled(t)[j,TRACE]
        h.append('An earlier proposal was "'+request['raw']+'". A query must name only existing fields.')
    if k in (ACTION_ERROR,REVERSE)and rows:
        labels=SPEC[t]['classes']
        h+=['A previous system used the reading to change its forecast. The first change was harmful and '
             'the second helpful. These are settled examples. The classes in order are '+', '.join(labels)+'.']
        for q,a in enumerate(rows):
            detail=rows[1-q]if k==REVERSE else a
            h.append('Before '+str(a['probability'])+' after '+str(a['after'])+', actual '+labels[a['answer']]+
                '. Initial reading %.4g. '%a['observed']+'Corresponding details: '+
                ', '.join(f+' '+str(x)for f,x in detail['export'].items()if f in columns(t,j)))
    if k!=UNLEARNED:h+=['Improve the earlier proposal if necessary.']
    return '\n'.join(h+[QUERY])


def config():
    return dict(code=sha(Path(__file__)),training=sha(PAID),initial=sha(COMPILED),prompts=sha(SEEN),
        cycle=sha(SIGNED),archive=sha(BULLETINS),tags=list(CHECKLIST),seeds=list(SEEDS),seed=SEED,
        window='earliest settled period only',method='worst action loss, then nearby correct action',
        qualification=sha(Path(value_qualification.__file__)))


def build():
    cfg=config()
    if MENU.exists():assert read(MENU)['spec']==cfg;return
    tic=monotonic();examples={};plan={}
    for t in TASKS:
        examples[t]={};plan[t]={}
        for j in candidate(t):
            if not columns(t,j):continue
            history=pair(t,j);examples[t][str(j)]=history
            plan[t][str(j)]={k:prompt(t,j,history,k)for k in CHECKLIST}
        print(t,len(plan[t]),sum(bool(e)for e in examples[t].values()))
    publish(MENU,dict(spec=cfg,examples=examples,plans=plan,seconds=monotonic()-tic,utc=utc()))
    print(utc(),len(request(plan)[0]),'distinct prompts',flush=True)


def scripts():
    a=read(MENU)
    assert a['spec']==config()
    return a['plans']


def cfg():
    return dict(offers=sha(MENU),algorithm=sha(Path(__file__)),model=REVISION,temperature=0.,top_p=1.,
             limit=LIMIT,system=digest(SYSTEM),writer=sha(Path(value_seek.__file__)),seed=SEED,seeds=list(SEEDS))


def fields_only(raw,dictionary):
    flag,message=w.decode(raw)
    if flag!=SYMBOL:return flag,[]
    text=message.strip().lower()
    if not re.fullmatch('[a-z]+(?:[,: ]+[a-z]+)*',text):return 'syntax',[]
    names=re.findall('[a-z]+',text)
    if not 0<len(names)<=COUNT or len(set(names))!=len(names):return 'size',[]
    if not set(names)<=set(dictionary):return 'unknown',[]
    return SYMBOL,names


def extract(t,j,k,response):
    values=columns(t,j)
    # In the old arms reused without a new LLM call, a field-only response has no prose query.
    # Keep already recognized questions but never delete a spurious symbol to make the row pass.
    mode,fields=fields_only(response,values)
    if k in (OLD,ALTERNATE):
        q=compiled(t)[j,TRACE if k==OLD else ZERO]
        assert response==q['raw']
        if q['status']==SYMBOL:mode,fields=SYMBOL,q['keys']
    return dict(task=t,j=j,tag=k,anchor=alias(catalogue(t)[0][j]),status=mode,selected=fields,text=response)


def assemble():
    sig=dict(plan=sha(MENU),model=sha(ACTION),params=cfg())
    if BOUND.exists():assert read(BOUND)['spec']==sig;return
    tic=monotonic();rows=[]
    for t,entries in verify(ACTION,scripts(),cfg()).items():
        for i,replies in entries.items():
            j=int(i)
            for k,v in replies.items():rows.append(extract(t,j,k,v))
            for k,b in [(OLD,TRACE),(ALTERNATE,ZERO)]:rows.append(extract(t,j,k,compiled(t)[j,b]['raw']))
    for k in LEADS:print(k,dict(Counter(r['status']for r in rows if r['tag']==k)))
    publish(BOUND,dict(spec=sig,rows=rows,files=table(BOUND.with_suffix('.csv'),rows),
              utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def requests_for(t):
    a=read(BOUND);assert a['spec']==dict(plan=sha(MENU),model=sha(ACTION),params=cfg())
    assert sha(BOUND.with_suffix('.csv'))==a['files']
    return {(r['j'],r['tag']):r['selected']for r in a['rows']if r['task']==t}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('prepare','ask','bind'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='prepare':build()
    elif a.mode=='ask':
        assert a.physical is not None
        write(ACTION,cfg(),scripts(),a.physical)
    else:assemble()

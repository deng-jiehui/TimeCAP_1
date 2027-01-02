"""Freeze requests before opening new texts. Separate independent, matched-day, and returned-volume controls."""
from value_appendices import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_appendices import split,terms,records,INVENTORY
from value_appendices import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_appendices import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_appendices import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask
from value_appendices import (ROOT,BANK,TRACK,ASSET,TYPE,DESCRIPTOR,FIRST_ID,sections,passage,spans,ref,
    title,end,visible,index)
import value_appendices
from value_pairedask import TOPICS as OLD,saved
from value_crossproposal import TOPICS as FIRST_TOPIC,interpreted
import value_crossproposal
from value_issuequery import (LOG,BOARD,BEFORE,ADDED,DELAYED,VERSION,split_by_issue,view,
    head_scores,choose,open_sections,take,issue_lookup)
from value_data import data,SETUP
import value_issuequery
from value_issuefiles import (FRESH,OLD_NEWS,WAIT,MODES,words,match,tag,loc,INBOX,PRIVATE,re)
import value_issuefiles
from value_issuenext import eligible_days,inbox,assemble
from value_topiccredit import split_times,evidence,MIN
from value_actionloss import control,infer
from value_singletest import (batches,subset_,possible,pay,amounts,accepted,MAXIMUM,
     RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,
     metadata,review_calibration,evaluate,reserve,result,pick)
from value_passagerevise import (BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS)
from value_crossproposal import display
import value_issuenext,value_topiccredit,value_actionloss,value_assimilate,value_singletest
from value_issuelexicon import (HISTORY,TRACES,HEADS,CUES,HINTS,STAR,WORD_LIMIT,clause,keys,parse,positions,
    headlines,retrieve,sparse,corpus,periods,stable,vocabulary,inspect,detail,grade,inventory,learn)
import value_issuelexicon
from value_issueask import (PLAN as PREVIEW,QUESTIONS as EARLIER,ANSWERS as FIRST_ANSWERS,
    STAT,EXTRA,SCHEME,TOP_REQUEST,CUE_REQUEST,brief,parents,ratings,cues as original,rank,
    questions as proposed,answers as preliminary,topic as original_header)
import value_issueask
from value_issueground import (PLAN,QUESTIONS,ANSWERS,BROAD,broad,questions,answers)
from value_topicprobe import gradients,orientation
from value_assimilate import normal
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,unique_int)
import value_topicprobe,value_issueground,value_countertest,value_soloarchive
from value_issuemenu import (METHOD,STOCK,MENU,AUTO,QUERY,TARGET,FULL,FULL_SAME,EVERY,EVERYTHING,PLAIN,
     WILD,WILD_NONE,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,REVERSE,NO_TRAIN,SLOTS,
     ADAPTED,SPANS,cue,optimize,index_,menus)
import value_issuemenu
from value_issueread import (PATH,ASSETS,PREPARED,DIRECTION,LEARNED,TYPES,all_receipts,counts,score,read_all,
     train_rows,vector,direction,estimate,datafile,play,training_data,replay,ledger,bids)
import value_issueread,value_crossoptions,value_topicvalue

TRIAL=METHOD
FOLDER=STOCK/'reservations'
DAY_AUTO='same_day'
FIX='exact_receipt'
SIMPLE='automatic_free'
FREE='labels_only'
FORCE='always_ask'
FORCE_ALL='every_date'
LEARNED_DAY='free_day'
CAP='shared'
CAP_AUTO='shared_auto'
PLAIN_READ='same_direction_free'
RECEIVED='reveal'
NO_PAY='always_adopt'
INDEPENDENT=(*SLOTS,DAY_AUTO,LEARNED_DAY,SIMPLE,FREE,FORCE,FORCE_ALL,*ADAPTED)
ASSIGN=(*INDEPENDENT,FIX)
REPLAY=(REDACT,ALWAYS,PLAIN_READ,NO_PAY,CAP,CAP_AUTO)
ARMS=(*ASSIGN,*REPLAY)
assert len(set(ARMS))==len(ARMS)


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,FULL,SIMPLE,DAY_AUTO,FIX,FIXED,SAME_CUE,REDACT,
               AUTO,TARGET,QUERY,NO_TOPIC,NO_WORD,NEITHER,WILD,PLAIN,EVERY]),
            QUERY+','+AUTO,TARGET+','+AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER,CAP+','+CAP_AUTO]


def further():
    return [','.join([BOTH,EVERYTHING,FORCE,FORCE_ALL,NO_PAY,ALWAYS,PLAIN_READ,FREE,LEARNED_DAY,
             WRONG,FIRST,POSITIVE,LEVEL_A,CONTROL,FAKE_TOPIC,FAKE_WORD,WILD_NONE]),
             ','.join([FULL,PRIMARY,SIMPLE]),','.join([WILD,WILD_NONE,PRIMARY,DAY_AUTO])]


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=TRIAL,source=sha(MENU),
        previous=sha(PREPARED),choices=list(ASSIGN),arms=list(ARMS),tests=primary(),extra=further(),
        modules=[sha(Path(m.__file__))for m in (value_issueread,value_issuemenu,value_crossoptions,
              value_topicvalue,value_soloarchive,value_singletest)])


def method(key):
    if key in (REDACT,ALWAYS,PLAIN_READ,CAP):return BOTH
    if key==CAP_AUTO:return DAY_AUTO
    if key==NO_PAY:return FORCE
    assert key in ASSIGN
    return key


def price(t,z,kind=DIRECTION):
    h=ledger(t,kind)
    assert max(h['end'].max(),menus()[t]['end'])<z['times'].min()
    return bids(h,z['p'].mean(0))


def assign(t,s):
    z=prior(t,s);possible_=possible(z)
    meta=dict(ids=z['ids'],eligible=possible_)
    if t not in eligible():return {k:np.full(len(possible_),-1,int)for k in INDEPENDENT}|meta
    m=menus()[t]
    options=m['options']
    u,v=price(t,z);a,b=price(t,z,LEARNED)
    d={k:reserve(u,idx,possible_)for k,idx in options.items()}
    main=d[BOTH]
    d[DAY_AUTO]=reserve_force(u,v,options[FULL],main>=0)
    d[LEARNED_DAY]=reserve_force(a,b,options[FULL],main>=0)
    d[SIMPLE]=reserve(a,options[FULL],possible_)
    d[FREE]=reserve(a,options[BOTH],possible_)
    d[FORCE]=reserve_force(u,v,options[BOTH],possible_)
    d[FORCE_ALL]=reserve_force(u,v,options[BOTH],np.ones_like(possible_))
    for k,lookup in m['paired'].items():
        d[k]=np.asarray([lookup[str(x)]if x>=0 else -1 for x in main],int)
    assert set(d)==set(INDEPENDENT)
    for k in (DAY_AUTO,LEARNED_DAY,WRONG,FIRST):
        np.testing.assert_equal(d[k]>=0,main>=0)
    return d|meta


def note(s):return FOLDER/s/'frozen.json'


@lru_cache(2)
def orders(s):
    f=note(s);tic=monotonic();settings=cfg(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        keys={};rows=[]
        for t in TASKS:
            p=f.parent/(t+'.npz');g=p.with_suffix('.json')
            if not g.exists():
                d=assign(t,s)
                write_file(p,d)
                rec=[dict(task=t,arm=k,n=len(d[k]),paid=int((d[k]>=0).sum()),
                           distinct=len(np.unique(d[k][d[k]>=0])))for k in INDEPENDENT]
                publish(g,dict(cfg=settings,rows=rec,file=sha(p)))
            h=read(g);assert h['cfg']==settings and h['file']==sha(p)
            rows+=h['rows'];keys[t]=sha(g)
            print(utc(),t,[(v['arm'],v['paid'])for v in h['rows']if v['arm']in(BOTH,FULL,AUTO,TARGET,QUERY,WILD)],flush=True)
        publish(f,dict(cfg=settings,files=keys,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    h=read(f)
    assert settings==h['cfg']and h['table']==sha(f.with_suffix('.csv'))
    return h


def paid(t,s):
    f=note(s).parent/(t+'.json');p=f.with_suffix('.npz')
    assert sha(f)==orders(s)['files'][t]and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as d:h=dict(d)
    np.testing.assert_equal(h['ids'],prior(t,s)['ids'])
    return h


def exact(q,fees,score_,fallback,auto):
    # A controlled substitution, never a policy. Preserve the original action where no automatic one fits.
    result=q.copy();rows=np.flatnonzero(q>=0);found=np.zeros(len(q),bool)
    for i in rows:
        j=q[i]
        ids=np.asarray(auto,int)
        same=ids[fees[i,ids]==fees[i,j]]
        if not len(same):continue
        values=score_[i,same]
        if not np.any(values>0.):values=fallback[i,same]
        result[i]=same[np.argmax(values)]
        found[i]=True
    np.testing.assert_equal(fees[rows,result[rows]],fees[rows,q[rows]])
    return result,found


def fixed(t,s):
    d=paid(t,s);q=d[BOTH]
    if t not in eligible():return d|{FIX:q,'matched':q>=0}
    m=menus()[t]
    fees=all_receipts(t,s,m['form'])['volume']
    a,b=price(t,prior(t,s))
    d[FIX],d['matched']=exact(q,fees,a,b,m['options'][FULL])
    return d


def union(d,n):
    mask=np.zeros((len(d[BOTH]),n),bool)
    for k in ASSIGN:
        q=d[k];r=np.flatnonzero(q>=0)
        mask[r,q[r]]=True
    return mask


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review'))
    orders(p.parse_args().stage)

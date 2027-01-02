"""Chronological user-independent measurements and conditional responses to word searches."""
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

from value_crossoptions import bids
import value_crossoptions,value_topicvalue
PATH=STOCK/'past'
ASSETS=BANK/'past'
PREPARED=PATH/'history.json'
DIRECTION='declared'
LEARNED='learned'
TYPES=(DIRECTION,LEARNED)


def all_receipts(t,s,program,mode=FRESH):
    d=inbox(t,s,mode)
    names=list(dict.fromkeys(r['topic']for r in program))
    choices={h:retrieve(t,s,h,mode)for h in names}
    row=np.column_stack([choices[r['topic']]for r in program])
    present=row>=0
    def get(x,default=0):
        out=np.full(row.shape,default,x.dtype)
        out[present]=x[row[present]]
        return out
    time=get(d['times'])
    assert np.all(time<d['cut'][:,None])and np.all(~present|(time>=d['left'][:,None]))
    return dict(position=row,receipt=get(d['ids'],-1),when=time,volume=get(np.diff(d['ptr'])))


def counts(t,s,rows,mode):
    # Only the actual union of paid positions needs to be read for prospective use.
    d=inbox(t,s,mode);out={}
    for j in rows:
        a,b=d['ptr'][j:j+2]
        c=Counter()
        for x in d['j'][a:b]:
            c.update(match(spans(int(x))))
        out[j]=c
    return out


def score(count,word,sign,total):
    # Count passages containing a word once, regardless of within-passage repetition.
    assert len(word)==len(sign)>0 and total>0
    hit=sum(count[x]for x in word)
    direction=sum(count[w]*s for w,s in zip(word,sign))
    return hit,direction/(total*np.sqrt(len(word)))if hit else np.nan


def read_all(t,s,program,allow=None,mode=FRESH):
    u=all_receipts(t,s,program,mode)
    valid=u['position']>=0
    if allow is None:allow=np.ones_like(valid)
    selected=allow&valid
    ids=np.unique(u['position'][selected])
    assert (ids>=0).all()
    d=counts(t,s,ids,mode)
    score_=np.full(valid.shape,np.nan);hit=np.zeros(valid.shape,int)
    for j,op in enumerate(program):
        for i in np.flatnonzero(selected[:,j]):
            loc=u['position'][i,j]
            hit[i,j],score_[i,j]=score(d[loc],op['terms'],op['sign'],u['volume'][i,j])
    # A document that contains no requested word cannot change the prior.
    assert np.array_equal(hit>0,np.isfinite(score_))
    assert not np.any((hit>0)&~selected)
    return {k:np.where(allow,x,-1 if k in ('receipt','position')else 0)for k,x in u.items()}|dict(
         count=hit,signal=score_,taken=allow,ix=inbox(t,s,mode)['ix'])


def train_rows(t):
    z=combine(t)
    rows=[read_all(t,s,menus()[t]['form'])for s in (EARLY,TRAIN)]
    full={k:np.concatenate([u[k]for u in rows])for k in rows[0]}
    pos=full['ix'].searchsorted(z['ix'])
    a={k:v[pos]for k,v in full.items()}
    np.testing.assert_equal(a['ix'],z['ix'])
    assert np.all(a['when']<z['times'][:,None])
    return a


def vector(program,k):
    a=np.zeros((len(program),k))
    for i,r in enumerate(program):a[i,r['a']]=-1.;a[i,r['b']]=1.
    return a


def direction(p,y,old,q,current,program):
    all_,ok=normal(old,current)
    centered=control(p,q,all_,ok)
    n=len(p);d=vector(program,p.shape[1])
    _,_,beta=gradients(centered[:n],p,y,d,ok[:n])
    dx=(centered[n:]*beta[None]).clip(-MAXIMUM,MAXIMUM)
    active=ok[n:]&(beta[None]>0.)
    assert not np.any(dx[~active])
    return dx[:,:,None]*d[None],active


def estimate(a,b,history,now,program,kind):
    assert kind in TYPES
    p=a['p'].mean(0);q=b['p'].mean(0)
    if kind==DIRECTION:x,valid=direction(p,a['y'],history,q,now,program)
    else:x,valid=infer(p,a['y'],history,q,now)
    assert np.isfinite(x).all()and np.max(abs(x),initial=0.)<=MAXIMUM+TOL
    assert not np.any(valid&~np.isfinite(now))and not np.any(x[~valid])
    return x,valid


def play(t,values,kind):
    z=combine(t);book=menus()[t];program=book['form']
    logs=[]
    for before,j in batches(z):
        if z['phase'][j[0]]==0:continue
        a,b=subset_(z,before),subset_(z,j);clock=int(b['times'].min())
        through=int(a['end'].max())
        assert max(through,book['end'])<clock
        x,hit=estimate(a,b,values[before],values[j],program,kind)
        logs.append(pay(b,x)|dict(shift=x,hit=hit,ids=b['ids'],through=np.full(len(j),through),index=j))
    h={k:np.concatenate([v[k]for v in logs])for k in logs[0]}
    y=subset_(z,h['index'])
    np.testing.assert_equal(y['ids'],prior(t,TRAIN)['ids'])
    assert h['through'].max()<prior(t,CLOSE)['times'].min()
    truth=accepted(y,h)
    return dict(gain=truth['gain'],delta=truth['delta'],active=truth['active'],scale=amounts(h),cal=h['p'],
           end=y['end'],through=h['through'],changed=truth['changed'],found=h['hit'])


def datafile(t):return ASSETS/(t+'.npz')


def spec():
    return dict(code=sha(Path(__file__)),program=sha(MENU),model=list(TYPES),seed=SEED,seeds=list(SEEDS),
          max_shift=MAXIMUM,minimum=ENOUGH,ridge=RIDGE,inputs=[sha(tag(s))for s in (EARLY,TRAIN)],
          dependencies=[sha(Path(m.__file__))for m in (value_issuemenu,value_assimilate,value_actionloss,
                 value_crossoptions,value_topicvalue,value_topicprobe,value_issuefiles)])


@lru_cache(1)
def replay():
    tic=monotonic();cfg=spec()
    if not PREPARED.exists():
        assert not (OUT/'frozen.json').exists()
        ASSETS.mkdir(mode=0o700,parents=True,exist_ok=True)
        results=[];files={}
        for t,g in menus().items():
            info=PATH/(t+'.json');p=datafile(t)
            if not info.exists():
                data_=train_rows(t);values=data_['signal']
                logs=[]
                for kind in TYPES:
                    h=play(t,values,kind)
                    data_.update({kind+'_'+k:v for k,v in h.items()})
                    positive=(h['gain'].sum(0)>PREMIUM)&(h['active'].sum(0)>=ENOUGH)&(h['delta'].sum(0)>=-TOL)
                    for name,opts in g['options'].items():
                        logs.append(dict(task=t,reader=kind,arm=name,unique=len(opts),
                            seen=int(np.isfinite(values[:,opts]).any(1).sum()),qualified=int(positive[opts].sum())))
                write_file(p,data_)
                publish(info,dict(cfg=cfg,file=sha(p),rows=logs))
            d=read(info);assert d['cfg']==cfg and d['file']==sha(p)
            files[t]=sha(info);results.extend(d['rows'])
            print(utc(),t,[(r['arm'],r['qualified'])for r in d['rows']if r['reader']==DIRECTION
                 and r['arm']in (BOTH,FULL,AUTO,WILD)],round(monotonic()-tic,2),flush=True)
        publish(PREPARED,dict(cfg=cfg,files=files,table=table(PREPARED.with_suffix('.csv'),results),
                seconds=monotonic()-tic,utc=utc()))
    a=read(PREPARED)
    assert a['cfg']==cfg and a['table']==sha(PREPARED.with_suffix('.csv'))
    return a


@lru_cache(6)
def training_data(t):
    f=PATH/(t+'.json')
    assert sha(f)==replay()['files'][t]and read(f)['file']==sha(datafile(t))
    with np.load(datafile(t),allow_pickle=False)as d:g=dict(d)
    np.testing.assert_equal(g['ix'],combine(t)['ix'])
    return g


def ledger(t,kind=DIRECTION):
    pre=kind+'_'
    return {k[len(pre):]:v for k,v in training_data(t).items()if k.startswith(pre)}


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),replay()['seconds'])

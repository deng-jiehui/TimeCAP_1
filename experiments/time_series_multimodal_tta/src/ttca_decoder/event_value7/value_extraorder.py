"""Before retrieval, require the paid signal to beat a free estimate of the reply on earlier dates."""
from value_data import (OUT,TASKS,SEED,SEEDS,SETUP,sha,Path,read,publish,table,monotonic,utc,np,
       ArgumentParser,lru_cache,digest,data)
from value_trials import freeze,review_calibration,mark as snapshot,pick,result,validate,strict
from value_assimilate import state,normal,fit_step,RIDGE
from value_firmness import origin,PRIMARY,PRIOR
from value_actionloss import (TRAIN,CLOSE,PHASES,EPSILON,UNIT,MAXIMUM,control,partitions,
        REGULARIZATION,ZOOM,infer,evaluate)
from value_purchases import (plans as price,post_value)
from value_contentscope import (TRAINED,context,truncate,exposure,FREE,EVEN,acquired,delivery)
from value_lexprice import ledger
from value_again import initial
from value_switchreader import AGENTS,check
from value_backcast import absent
import value_livepair,value_contentscope,value_lexprice,value_actionloss,value_assimilate,value_again,value_purchases
from itertools import chain
from value_knownpart import (DIARY,STORAGE,RAW,KNOWN,NEW,FIT,REBUILT,BLOCKS,AT_TIME,
    PREDICTED,ARCHIVE,MATCH,CALIBRATED,COST_FREE,MODELS,TOL,field_basis,expected,limit,
    routine,propose,feedback,readback)
from value_linecredit import take
import value_knownpart,value_switchreader
from value_lexprice import prepare,observe
from value_lexbid import (TRIAL as SEEDING,MAIN,LEXICAL,COMMON,BRIDGE,proposal,decide,
     T0,T1,T2,LLM,PRF,BASE,WRITERS,METHODS,billed,matched,service_count,restricted,
     truncate as shorter)
from value_livebid import forecast,fixed
from value_liveissue import path as current_archive
from value_purchases import weights as familiarity,value as estimate,DYNAMIC
from value_lexfetch import phase as indexed
import value_livebid,value_lexbid,value_liveissue
from itertools import product

TRIAL='extraorder'
SPACE=DIARY/TRIAL
EARN='earned'
FIXED='old'
SHIFT='shifted'
PAIRED='paired'
REFIT='refit'
WAYS=(EARN,FIXED,SHIFT,PAIRED,REFIT)
BOTH='both'
SUBJECT='subject'
TERM='term'
INITIAL='initial'
MATCHED='automatic'
MANUAL='literal'
GATES=(BOTH,SUBJECT,TERM,MATCHED,MANUAL,INITIAL)
NO_STOP='constant'


def surplus(h,other,w):
    # First aggregate over the same dated occasions. Do not subtract an oracle maximum per row.
    # Positive price requires the historical paid gain to beat keeping the prior and its free forecast.
    g=h['brier'];n=h['net']
    free=other['brier'];flips=other['net']
    assert np.array_equal(h['example'],other['example'])
    assert g.shape==free.shape==n.shape==flips.shape
    native,raw=estimate(g,n,h['active'],w)
    incremental,_=estimate(g-free,n-flips,h['active'],w)
    return np.minimum(native,incremental),raw


def pricebook(h,z,t,mode):
    first=h['memo']
    if mode==FIXED:return price(h,z)
    if mode==REFIT:return price(h|dict(memo=feedback(t,first,FIT)),z)
    free=feedback(t,first,PREDICTED if mode==PAIRED else KNOWN)
    if mode==SHIFT:
        # Preserve the pairing between the outcomes of the paid and unpaid replies.
        n=max(1,len(first['example'])//2)
        def after(source):
            return source|{k:np.roll(source[k],n,axis=0)for k in ('brier','net')}
        first=after(first);free=after(free)
    p=z['p'].mean(0)
    w=familiarity(p,first['prob'])
    v=familiarity(p,first['prob'],False)
    local,raw=surplus(first,free,w);unconditional,_=surplus(first,free,v)
    return dict(w=w,p=p,raw=raw,conditional=np.sqrt(unconditional*local),pooled=unconditional)


def service(h,ids):
    names=np.asarray([k['channel']for k in h['keys']],str)
    active=ids>=0
    label=np.full(len(ids),'',dtype='U32')
    label[active]=names[ids[active]]
    return label


def designate(h,z,meta,reach,versions,design,required=None,force=False):
    n=len(z['ix']);i=np.arange(n);k=len(h['keys'])
    ids=np.full(n,-1,int);bid=np.full(n,-np.inf);revision=np.full(n,-1,int)
    if not k:return ids,revision
    constrain=service(h,required)if required is not None else None
    for step,v in enumerate(versions):
        candidate,_,strength=proposal(h,z,meta,v,design,constrain)
        viable=(candidate>=0)
        if required is not None:viable&=required>=0
        elif not force:viable&=(strength>EPSILON)&reach[i,candidate]
        change=viable&(strength>bid+EPSILON)
        ids[change]=candidate[change];bid[change]=strength[change];revision[change]=step
    if required is not None:
        np.testing.assert_array_equal(ids>=0,required>=0)
        np.testing.assert_array_equal(service(h,ids),constrain)
    return ids,revision


def orders(t,s):
    z=origin(t,s,PRIMARY)
    h,reach=prepare(t,s,z)
    fees={k:pricebook(h,z,t,k)for k in WAYS}
    n=len(z['ix'])
    result_={};edits={};grid=(
      (BOTH,(T1,T2),LLM),(SUBJECT,(T1,T2),PRF),(TERM,(T0,),LLM),
      (MATCHED,(T0,),PRF),(MANUAL,(T1,T2),BASE),(INITIAL,(T1,),LLM))
    def add(label,basis,version,words,required=None,force=False):
        result_[label],edits[label]=designate(h,z,fees[basis],reach,version,words,required,force)
    for version,who,words in grid:
        add(version,EARN,who,words)
    for k in WAYS:
        if k==EARN:continue
        add(k,k,(T1,T2),LLM)
    add(NO_STOP,EARN,(T1,T2),LLM,force=True)
    add('no_stop_auto',EARN,(T0,),PRF,force=True)
    for slot,anchor in (('program',BOTH),('auto',MATCHED)):
        for label,who,words in grid:
            name=slot+'_'+label
            if label==anchor:
                result_[name]=result_[anchor];edits[name]=edits[anchor]
            else:add(name,EARN,who,words,result_[anchor])
        for k in (FIXED,SHIFT):
            add(slot+'_'+k,k,(T1,T2),LLM,result_[anchor])
    # Same conditions as the prior, independent of current receipts and amounts.
    assert all(a.shape==(n,)for a in result_.values())
    return result_,edits


def path(s):return SPACE/s/'orders.json'


def config(s):
    return dict(script=sha(Path(__file__)),stage=s,seeds=list(SEEDS),seed=SEED,history=sha(STORAGE),
       funds=sha(TRAINED),inputs=sha(indexed(s)),source=sha(snapshot(SEEDING,s)),
       engine=[sha(Path(m.__file__))for m in
         (value_lexprice,value_purchases,value_knownpart,value_lexbid,value_assimilate)])


def run(s):
    tic=monotonic();p=path(s);cfg=config(s)
    if p.exists():assert read(p)['spec']==cfg;return
    files={};notes=[]
    for t in TASKS:
        f=p.parent/(t+'_plan.json')
        if not f.exists():
            requested,authority=orders(t,s)
            publish(f,dict(task=t,spec=cfg,orders={k:v.tolist()for k,v in requested.items()},
                     revisions={k:v.tolist()for k,v in authority.items()}))
        x=read(f);assert x['spec']==cfg
        files[t]=sha(f)
        for k,v in x['orders'].items():
            q=np.asarray(v)
            notes.append(dict(task=t,policy=k,dates=len(q),queries=int((q>=0).sum()),
                revisions=int((np.asarray(x['revisions'][k])==1).sum()),unique=len(set(q[q>=0]))))
        print(utc(),t,sum(v>=0 for v in x['orders'][BOTH]),flush=True)
    publish(p,dict(spec=cfg,files=files,counts=table(p.with_suffix('.csv'),notes),utc=utc(),seconds=monotonic()-tic))


def plan(t,s):
    p=path(s);f=p.parent/(t+'_plan.json');record=read(p)
    assert record['spec']==config(s)and record['files'][t]==sha(f)
    return {k:np.asarray(v,int)for k,v in read(f)['orders'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)

"""Freeze all search decisions before seeing any response on the target segment."""
from value_pairedask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,SPEC,write_file,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_pairedask import (fixed,normalize,query,labels,load,calendar,state,MAX_AGE,DIM,
    STORE,FIRST_DIR,STORE_PAIRS,SEARCH,TOPICS,AUTO,CLASS,TASK,BASIC,HELP,DEFAULTS,
    prompt,settings,draft,saved,automatic,strings,params,embed,probes)
from value_publicationindex import (RECORD,LOCAL,STAGES,facts,layout,visible,note,path,cfg,
   prepare_stage,index,mapping,document_rank,shelves,addresses,retrieve,values)
import value_pairedask,value_publicationindex,value_meaningbank
from value_passagecredit import (MEMO,DYNAMIC,TYPICAL,ABSOLUTE,BLIND,TASK_FIRST,CUE_FIRST,STATIC,
     TREAT,REFERENCE,FAMILY,LAMBDA,design,requests,weight,fit,scale,features,steps,evidence,grade,UNIT)
import value_passagecredit
from value_passagerevise import (EDIT,TAG,BOOK,BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,
    FAKE_WORD,FACTOR,LEVELS,history,revise,edits,all_items)
import value_passagerevise
from value_publicationplan import (CHART,PLAN,HISTORY,LEARNED,DATA,DIRECT,FULL,MENU,PEER,TITLE,
    BASIC_TOPIC,EARLIER,EARLY_TERM,NO_FITTING,LOCKED,CONSTANT,HISTORIC,HISTORIC_TOPIC,SAME_DAY,
    PAIRS,alternatives,historic,fresh,configure,catalog,program)
import value_publicationplan
from value_publicationlearn import (RESULT,VIEWS,TREATMENTS,asset,notice,vector,issued,joined,
    join_values,training,learn,earned,outcome,value,weights)
import value_publicationlearn
from value_caseorders import reserve_force
import value_caseorders

TRIAL='publicationcontrol'
ORDERS=STORE/'orders'
NO_PROOF='unmatched'
MANDATORY='mandatory'
AVAILABLE='possible'
RAW_CHOICE='raw_choice'
TYPICAL_CHOICE='typical_choice'
NO_HOLD_PAY='unpriced'
FREEDOM='automatic_optional'
PRESELECT='initial_days'
UNIVERSAL='mandatory_auto'
PASSAGE='mandatory_same_doc'
SOURCE_ONLY='mandatory_same_terms'
OPTIONS=(*MENU,*PAIRS,SAME_DAY,NO_PROOF,MANDATORY,AVAILABLE,RAW_CHOICE,TYPICAL_CHOICE,NO_HOLD_PAY,
         FREEDOM,PRESELECT,UNIVERSAL,PASSAGE,SOURCE_ONLY)
SHARED=(TITLE,CUE_FIRST,PEER,HISTORIC,SAME_DAY)
PIN='frozen_'
SAME_QUERY=(ABSOLUTE,TYPICAL,REDACT,ALWAYS)
LABELS=(*OPTIONS,*SAME_QUERY,*(PIN+k for k in SHARED))


def shortlist(d,c):
    # Require an extra benefit relative to task-wording in the very same document.
    # At fixed cost this tests the second search operation against an actual matched purchase.
    out=np.ones(len(c['program']),bool)
    levels=outcome(d);total=levels['gain'].sum(0);net=levels['delta'].sum(0)
    for j in c['options'][BOTH]:
        ctrl=c['match'][TITLE][str(j)]
        assert c['program'][ctrl][0]==c['program'][j][0]
        out[j]=(total[j]>total[ctrl])and net[j]>=net[ctrl]-TOL
    return out


def order(c,allowed,prices,check,backup):
    menu=c['options'];x=prices[DYNAMIC]
    a={k:reserve(x,menu[k],allowed)for k in MENU}
    a[NO_PROOF]=a[BOTH]
    a[BOTH]=reserve(x*check[None],menu[BOTH],allowed)
    # Full four-cell training comparisons use the same unconstrained rule in every cell.
    use=a[BOTH]>=0
    for k in PAIRS:
        u=c['match'][k]
        a[k]=np.asarray([u[str(i)] if i>=0 else -1 for i in a[BOTH]],int)
    a[SAME_DAY]=reserve_force(x,backup,menu[LEARNED],use)
    a[FREEDOM]=reserve(x,menu[LEARNED],use)
    a[AVAILABLE]=reserve_force(x,backup,menu[BOTH],allowed)
    a[MANDATORY]=reserve_force(x,backup,menu[BOTH],np.ones_like(allowed))
    always=a[MANDATORY]
    a[UNIVERSAL]=reserve_force(x,backup,menu[LEARNED],always>=0)
    for k,peer in ((PASSAGE,TITLE),(SOURCE_ONLY,CUE_FIRST)):
        a[k]=np.array([c['match'][peer][str(j)]if j>=0 else -1 for j in always],int)
        np.testing.assert_equal(always>=0,a[k]>=0)
    a[PRESELECT]=reserve_force(x,backup,menu[FIRST],use)
    a[NO_HOLD_PAY]=reserve(prices['full'],menu[BOTH],allowed)
    a[RAW_CHOICE]=reserve(prices[ABSOLUTE],menu[BOTH],allowed)
    a[TYPICAL_CHOICE]=reserve(prices[TYPICAL],menu[BOTH],allowed)
    for k in SHARED:np.testing.assert_equal(a[k]>=0,use)
    assert set(a)==set(OPTIONS)and np.all(~use|allowed)
    return a


def buy(t,s):
    z=prior(t,s);allowed=possible(z);n=len(allowed)
    if t not in eligible():
        return {k:np.full(n,-1,int)for k in OPTIONS}|dict(ids=z['ids'],allowed=allowed)
    d=earned(t);c=catalog()[t]
    np.testing.assert_equal(d['ids'],prior(t,TRAIN)['ids'])
    assert d['end'].max()<min(z['times'])
    baseline=z['p'].mean(0);old=d['p']
    prices={k:price(outcome(d,k),baseline,old)for k in (*VIEWS,'full')}
    u=outcome(d)
    _,backup=value(u['gain'],u['delta'],u['active'],weights(baseline,old))
    backup=np.where(u['active'].sum(0)[None]>=ENOUGH,backup,-np.inf)
    check=shortlist(d,c)
    plan_=order(c,allowed,prices,check,backup)
    return plan_|dict(ids=z['ids'],allowed=allowed,price=prices[DYNAMIC],checked=check)


def config(s):
    return dict(stage=s,script=sha(Path(__file__)),trial=TRIAL,seed=SEED,seeds=list(SEEDS),
      inputs=metadata(s),training=sha(RESULT),searches=sha(PLAN),assess=list(LABELS),
      code=[sha(Path(m.__file__))for m in (value_publicationlearn,value_caseorders)])


def meta(s):return ORDERS/s/'complete.json'


@lru_cache(2)
def register(s):
    tic=monotonic();learn()
    f=meta(s);cfg_=config(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};rows=[]
        for t in TASKS:
            h=f.parent/(t+'.json');p=h.with_suffix('.npz')
            if not h.exists():
                plan_=buy(t,s)
                costs=[dict(task=t,arm=k,assigned=len(plan_[k]),eligible=int(plan_['allowed'].sum()),
                       calls=int((plan_[k]>=0).sum()),distinct=len(np.unique(plan_[k][plan_[k]>=0])))
                    for k in OPTIONS]
                write_file(p,plan_);publish(h,dict(spec=cfg_,counts=costs,file=sha(p)))
            g=read(h);assert g['spec']==cfg_ and g['file']==sha(p)
            files[t]=sha(h);rows+=g['counts']
            print(utc(),t,[(r['arm'],r['calls'])for r in g['counts']if r['arm']in
                         (BOTH,LEARNED,NO_PROOF,RAW_CHOICE)],flush=True)
        publish(f,dict(spec=cfg_,files=files,counts=table(f.with_suffix('.csv'),rows),
                    utc=utc(),seconds=monotonic()-tic))
    d=read(f);assert d['spec']==cfg_ and sha(f.with_suffix('.csv'))==d['counts']
    return d


def commands(t,s):
    m=register(s);h=meta(s).parent/(t+'.json');p=h.with_suffix('.npz')
    assert m['files'][t]==sha(h)and read(h)['file']==sha(p)
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_equal(d['ids'],prior(t,s)['ids'])
    return {k:d[k]for k in OPTIONS}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review'))
    register(p.parse_args().stage)

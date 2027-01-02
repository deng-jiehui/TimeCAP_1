"""Factorial proposals with matched reservations and the full set of unprompted alternatives."""
from value_reachwrite import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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
from value_reach import SCOPE,CACHE,PLANS,prepare_history,memory,avg,features,association,score
from value_crossproposal import intro,TOPICS as OLD,interpreted
from value_funnelask import descriptions,group
from value_crossproposal import code,cleanse
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_reach,value_funnelask,value_crossconfirm
from value_reachask import TOPICS,TAG,topics,statements,vectors
from value_topicprobe import gradients
from value_actionloss import infer
import value_reachask,value_topicprobe,value_actionloss
from value_reachcontrast import PROFILE,EPS,projection,out,numerical,prices,catalog
from value_crosssearch import DEPTH
import value_reachcontrast
from value_reachwrite import GEN,CATALOG,KEY,ready
from value_issuemenu import (AUTO,TARGET,FULL,EVERY,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,CONTROL,LEVEL_A)
from value_issueread import DIRECTION,LEARNED,TYPES
from value_issuecost import (DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
        PLAIN_READ,NO_PAY,exact)
import value_reachwrite,value_issuemenu,value_issueread,value_issuecost

from itertools import combinations
TRIAL='breadth'
STOCK=SCOPE/'allocation'
MENU=STOCK/'proposals.json'
QUERY=EXTRA
WILD='words_only'
TOPIC_ONLY='topic_only'
FIRST_FOUND='first_reply'
GENERAL='forecast_only'
ALL_PROVIDERS='all_reports'
PERMUTE='rotate'
UNIT_SET='one_measurement'
SLOTS=(*SCHEME,AUTO,TARGET,FULL,EVERY,WILD,TOPIC_ONLY,FIRST_FOUND,GENERAL,ALL_PROVIDERS,UNIT_SET)
ADAPTED=(FIXED,SAME_CUE,WRONG,FIRST,PERMUTE,LEVEL_A,CONTROL)


def identity(a,b,w,j):
    w=np.asarray(w,float)
    if j<0 or not np.any(w):return None
    assert np.isfinite(w).all()and abs(np.abs(w).sum()-1.)<1.e-8
    if a>b:a,b=b,a;w=-w
    assert a<b
    return a,b,int(j),tuple(w.tolist())


def ranked(v):
    ok=np.flatnonzero(v['valid'])
    scores=np.array(v['gain'])
    return ok[np.argsort(-scores[ok],kind='stable')].tolist()


def maximal(w):
    u=np.zeros_like(w)
    j=np.argmax(np.abs(w));u[j]=np.sign(w[j])
    return u


def menu(t):
    data={(r['slot'],r['arm']):r for r in ready()if r['t']==t}
    forms={};opts={k:[]for k in SLOTS};pairs={k:{}for k in ADAPTED}
    def add(a,b,w,j,k=None):
        key=identity(a,b,w,j)
        if key is None:return -1
        v=forms.setdefault(key,len(forms))
        if k is not None:opts[k].append(v)
        return v
    def action(v,j,k=None):
        return add(v['a'],v['b'],v['weight'],j,k)
    for i,r in plan(t).items():
        slot=int(i);a,b=r['a'],r['b']
        auto=data[slot,EXTRA];goal=data[slot,BOTH]
        for row,k in ((auto,AUTO),(goal,TARGET)):
            ordered=ranked(row)
            for j in ordered[:DEPTH]:action(row,j,k)
            for j in ordered:action(row,j,FULL if k==AUTO else ALL_PROVIDERS)
        for k,label in ((WILD,'words'),(TOPIC_ONLY,'title'),(GENERAL,'task')):
            for j in goal['menu'].get(label,[]):action(goal,j,k)
        for label in SCHEME:
            v=data[slot,label];chosen=v['menu'].get('generated',[])
            for rank,j in enumerate(chosen):
                number=action(v,j,label);assert number>=0
                if label!=BOTH:continue
                if rank==0:opts[FIRST_FOUND].append(number)
                w=np.asarray(v['weight'])
                u=ranked(v);assert j in u
                q=data[slot,NO_WORD]['menu'].get('generated',[])
                hidden=data[slot,NO_TOPIC]
                choices={FIXED:action(auto,j),SAME_CUE:action(v,u[rank]),
                    WRONG:add(a,b,-w,j),FIRST:add(a,b,maximal(w),j),
                    PERMUTE:add(a,b,np.roll(w,1),j),
                    CONTROL:action(hidden,j),LEVEL_A:action(v,q[rank])if rank<len(q)else -1}
                for k,m in choices.items():pairs[k].setdefault(str(number),m)
    # Every observed unit, its negation, and all statistical combinations get access
    # to the same eligible source panel without a language shortlist.
    h=memory(t)
    for a,b in combinations(range(len(SPEC[t]['classes'])),2):
        for j,e in zip(*np.where(h['n']>=K)):
            u=np.eye(h['n'].shape[-1])[e]
            for w in (u,-u):add(a,b,w,j,UNIT_SET)
    opts[FULL].extend(opts[UNIT_SET])
    opts[EVERY]=opts[ALL_PROVIDERS]+opts[FULL]
    assert opts[FULL]
    for k,x in opts.items():opts[k]=unique_int(x)
    for k,x in pairs.items():assert set(map(int,x))==set(opts[BOTH])
    for k in (WRONG,FIRST,PERMUTE,FIXED,SAME_CUE):
        assert min(pairs[k].values(),default=0)>=0
    assert set(opts[BOTH])<=set(opts[ALL_PROVIDERS])
    programs=[dict(a=int(a),b=int(b),source=j,weight=list(w))for a,b,j,w in forms]
    return dict(form=programs,options=opts,paired=pairs,end=int(h['through']))


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),slots=list(SLOTS),adapt=list(ADAPTED),
           depth=DEPTH,feedback=sha(PLANS),topics=sha(PROFILE),search=sha(CATALOG),modules=[sha(Path(m.__file__))
                 for m in (value_reachcontrast,value_reachwrite,value_issuemenu)])


@lru_cache(1)
def menus():
    tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        pack={t:menu(t)for t in TASKS if t in eligible()}
        rows=[dict(task=t,arm=k,n=len(u),total=len(m['form']))for t,m in pack.items()for k,u in m['options'].items()]
        publish(MENU,dict(cfg=cfg(),tasks=pack,key=digest(pack),utc=utc(),seconds=monotonic()-tic,
              table=table(MENU.with_suffix('.csv'),rows)))
    m=read(MENU)
    assert m['cfg']==cfg()and m['key']==digest(m['tasks'])and m['table']==sha(MENU.with_suffix('.csv'))
    return m['tasks']


if __name__=='__main__':
    ArgumentParser().parse_args()
    for t,v in menus().items():print(utc(),t,len(v['form']),{k:len(j)for k,j in v['options'].items()})

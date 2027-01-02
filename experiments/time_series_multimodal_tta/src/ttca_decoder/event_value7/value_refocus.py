"""Keep the exact searches and interpretation inventory, learn only polarity from older outcomes."""
from value_reachtrial import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,combine,prior,eligible,TRAIN,EARLY,CLOSE,PRIMARY,PRIOR,
    REDACT,ALWAYS,starting,strict,mark,freeze,review_calibration,evaluate,reserve,result,pick,
    SCOPE,CACHE,PLANS,PROFILE,CATALOG,TOPIC,TEXT,KEY,META,SCHEME,EXTRA,TAG,memory,archive,ready,
    vectors,prices,out,plan,DEPTH,LEVELS,BOTH,NEITHER,NO_TOPIC,NO_WORD,
    SHUFFLED,FLIPPED,CONTROL,LEVEL_A,WRONG,FIRST,ADAPTED,FIXED,SAME_CUE,QUERY,AUTO,
    TARGET,FULL,EVERY,WILD,TOPIC_ONLY,FIRST_FOUND,GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,
    DIRECTION,LEARNED,TYPES,DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
    PLAIN_READ,NO_PAY,exact,MISSED,PREVIOUS,bids,possible,unique_int,reserve_force,time_table,read_reports,
    solve,method,serve,MAXIMUM,TOL,ENOUGH,PREMIUM,K,EPS)
from value_reachcontrast import similarities
from value_reachmenu import identity,ranked,maximal
import value_reachtrial as base,value_reachmenu as programs,value_reachcost as pricing
import value_reachread as model,value_reachcontrast as survey,value_reachwrite as writing

TRIAL='focus'
STOCK=SCOPE/'reading'
MENU=STOCK/'expressions.json'
DIRECTED='original_formula'
ALSO='expanded'
FIX_REQUEST='same_request'
FIX_NEGATE='same_request_negative'
FIX_FREE='same_request_direct'
FIX_CLASS='same_target'
FIXED_RECEIPTS=(FIX_REQUEST,FIX_NEGATE,FIX_FREE,FIX_CLASS)
SLOTS=(*programs.SLOTS,)


def oriented(x,y,history,good):
    # Whether either description retrieves an issue is distinct from which answer it supports.
    affinity=np.maximum(x,y)
    if not good.any():return np.zeros_like(affinity)
    focused=np.where(good,np.maximum(affinity-affinity[good].mean(),0.),0.)
    return out(focused*history.mean(0))


def refocus(t,v,h):
    if not any(v['valid'])or v['arm']==EXTRA:return v
    p=vectors()
    x,y=(similarities(t,v[k],p)for k in ('for_','against'))
    w=oriented(x,y,h['corr'][:,:,v['a'],v['b']],(h['n']>=K).any(0))
    ok,n,g=prices(h,w)
    # Don't silently issue a different query. Missing support at read time falls back.
    return v|dict(weight=w.tolist(),gain=g.tolist(),revised=ok.tolist())


def identities(m):
    keys={identity(v['a'],v['b'],v['weight'],v['source']):i for i,v in enumerate(m['form'])}
    assert len(keys)==len(m['form'])and None not in keys
    return keys


def revised(t):
    original=programs.menus()[t]
    old=identities(original);code=old.copy()
    opts={k:[]for k in SLOTS};pairs={k:{}for k in ADAPTED}
    link={k:{}for k in FIXED_RECEIPTS}
    h=memory(t)
    def action(v,j,label=None,formula=None):
        w=v['weight']if formula is None else formula
        key=identity(v['a'],v['b'],w,j)
        if key is None:return -1
        i=code.setdefault(key,len(code))
        if label is not None:opts[label].append(i)
        return i
    for label in (FULL,AUTO,UNIT_SET,EXTRA):
        opts[label]=original['options'][label].copy()
    rows={(u['slot'],u['arm']):u for u in ready()if u['t']==t}
    updated={k:refocus(t,v,h)for k,v in rows.items()}
    for key,r in plan(t).items():
        i=int(key);previous=rows[i,BOTH]
        goal=updated[i,BOTH];stats_=updated[i,EXTRA]
        top=ranked(goal)
        for j in top:action(goal,j,ALL_PROVIDERS)
        for j in top[:DEPTH]:action(goal,j,TARGET)
        for k,label in ((WILD,'words'),(TOPIC_ONLY,'title'),(GENERAL,'task')):
            for j in goal['menu'].get(label,[]):action(goal,j,k)
        for arm in SCHEME:
            if arm==EXTRA:continue
            v=updated[i,arm]
            for position,j in enumerate(v['menu'].get('generated',[])):
                x=action(v,j,arm)
                if arm!=BOTH:continue
                initial=old[identity(v['a'],v['b'],previous['weight'],j)]
                w=np.asarray(v['weight'])
                alt=action(v,j,formula=-w)
                new={FIX_REQUEST:x,FIX_NEGATE:alt,FIX_FREE:x,FIX_CLASS:action(stats_,j)}
                for k,n in new.items():link[k].setdefault(str(initial),n)
                if x<0:continue
                if position==0:opts[FIRST_FOUND].append(x)
                q=updated[i,NO_WORD]['menu'].get('generated',[])
                if position>=len(q):q=[]
                answers={FIXED:new[FIX_CLASS],SAME_CUE:action(goal,top[position]),
                    FIRST:action(v,j,formula=maximal(w)),WRONG:alt,PERMUTE:action(v,j,formula=np.roll(w,1)),
                    LEVEL_A:action(v,q[position])if q else -1,CONTROL:action(updated[i,NO_TOPIC],j)}
                for k,n in answers.items():pairs[k].setdefault(str(x),n)
    opts[EVERY]=opts[FULL]+opts[ALL_PROVIDERS]
    for k,x in opts.items():opts[k]=unique_int(x)
    for k,x in pairs.items():assert set(map(int,x))==set(opts[BOTH])
    for k,x in link.items():
        assert set(map(int,x))==set(original['options'][BOTH])and min(x.values(),default=0)>=0
    forms=[dict(a=int(a),b=int(b),source=j,weight=list(w))for a,b,j,w in code]
    assert forms[:len(old)]==original['form']
    return dict(form=forms,offset=len(old),end=original['end'],paired=pairs,options=opts,links=link)


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),previous=sha(programs.MENU),
          topics=sha(PROFILE),search=sha(CATALOG),terms=sha(META/(TAG+'.json')),history=sha(PLANS),
          modules=[sha(Path(m.__file__))for m in (programs,survey,writing)])


@lru_cache(1)
def menus():
    tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        pack={t:revised(t)for t in TASKS if t in eligible()}
        rows=[dict(task=t,arm=k,n=len(u),total=len(m['form']))for t,m in pack.items()for k,u in m['options'].items()]
        publish(MENU,dict(cfg=cfg(),tasks=pack,key=digest(pack),utc=utc(),seconds=monotonic()-tic,
              table=table(MENU.with_suffix('.csv'),rows)))
    m=read(MENU)
    assert m['cfg']==cfg()and m['key']==digest(m['tasks'])and m['table']==sha(MENU.with_suffix('.csv'))
    return m['tasks']


if __name__=='__main__':
    ArgumentParser().parse_args()
    for t,v in menus().items():print(utc(),t,len(v['form']),{k:len(j)for k,j in v['options'].items()})

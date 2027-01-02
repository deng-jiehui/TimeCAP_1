"""Freeze retrieval options before exposure to pricing/evaluation dates. Same reader for every arm."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

from value_wirelearn import (LEDGER,learn,memory,first_left,screen,name,groups,auto)
import value_wirelearn,value_crossproposal

from value_wireask import (TOPICS,FOLLOW,STEP,topics,vectors,find,texts)
import value_wireask

from itertools import combinations
from value_wireask import index

TRIAL='reading'
MENU=BASE/'candidate_pairs.json'
AUTO='numeric_pair'
TARGET='authored_header'
QUERY=EXTRA
WIDE='automatic'
SINGLE='automatic_single'
FIRST_ONLY='only_first'
EARLIER='no_prices'
PEER='automatic_no_prices'
CPI='prices_only'
REPLACE='unconditional'
EACH='all_pairs'
LEARNED=(*SCHEME,AUTO,TARGET,WIDE,SINGLE,FIRST_ONLY,EARLIER,PEER,CPI,REPLACE,EACH)


def marginal(t,text,j):
    if not text:return -1
    # Rank the follow-up among all previously supported issuers except the one already purchased.
    i,x=index(t,TEXT);v=listings(t)
    valid=(v['issuer'][i]!=v['issuer'][j])
    if not valid.any():return -1
    q=vectors(TEXT)[signature(query(text,2))].astype(float)
    return int(i[np.argmax(np.where(valid,x@q,-np.inf))])


def options(t):
    v=listings(t);train=memory(t)
    columns=np.flatnonzero(train['enough'])
    news=v['kind']==NEW
    menu={k:[]for k in LEARNED};pairs={};log=[]
    def include(arm,j,k=-1):
        j,k=int(j),int(k)
        if j<0:return
        assert train['enough'][j]
        if k>=0:
            assert train['enough'][k]and v['issuer'][j]!=v['issuer'][k]
        element=pairs.setdefault((j,k),len(pairs))
        if element not in menu[arm]:menu[arm].append(element)

    # Statistical access with no generated vocabulary. Offer every admissible first reading.
    # Extend each by the strongest incremental second measurement for each class contrast.
    outcome=list(combinations(range(train['labels'].shape[1]),2))
    for j in columns:
        include(SINGLE,j);include(WIDE,j)
        include(CPI if news[j]else PEER,j)
    for j in columns:
        for a,b in outcome:
            r=dict(a=a,b=b)
            k=auto(t,r,int(j),rank=0)
            if k>=0:include(WIDE,j,k)
            if not news[j]:
                p=k if k>=0 and not news[k]else auto(t,r,int(j),rank=0,limit=~news)
                if p>=0:include(PEER,j,p)
    # The compact statistical menu has exactly the same proposal opportunities as the language arms.
    for r in plan(t).values():
        j=auto(t,r)
        if j<0:continue
        k=auto(t,r,j,rank=0)
        include(AUTO,j);include(AUTO,j,k)

    for d in topics(TEXT):
        if d['t']!=t:continue
        arm=d['arm'];j,k=d['first'],d['second']
        if j<0:continue
        include(arm,j)
        if k>=0:include(arm,j,k)
        if arm!=BOTH:continue
        include(FIRST_ONLY,j)
        alt=auto(t,d,j,rank=0)
        include(TARGET,j);include(TARGET,j,alt)
        # Keep both strings fixed. Re-resolve against the old catalogue without price reports.
        a=find(t,d['topic'],limit=~news)
        b=find(t,d['query'],a,limit=~news)if a>=0 else -1
        include(EARLIER,a);include(EARLIER,a,b)
        # Resolve the second query without seeing the conditional score (still a different entity).
        p=marginal(t,d['query'],j)
        include(REPLACE,j);include(REPLACE,j,p)
        log.append(dict(t=t,slot=d['slot'],topic=d['topic'],query=d['query'],first=j,second=k,
            automatic_second=alt,without_release_1=a,without_release_2=b,unconditional=p))

    # Also make the auction over the union available as an aggressive selection control.
    menu[EACH]=list(range(len(pairs)))
    forms=[list(k)for k in pairs]
    link=[pairs[(j,-1)]for j,k in pairs]
    assert all(forms[u][1]==-1 for u in link)
    assert all(len(set(z))==len(z)for z in menu.values())
    info=dict(forms=forms,options=menu,single=link,log=log,through=int(train['last']))
    return info


def spec():
    return dict(code=sha(Path(__file__)),ledger=sha(LEDGER),seeds=list(SEEDS),seed=SEED,
       first=sha(TOPICS),follow=sha(FOLLOW),arms=list(LEARNED),parents=[
            sha(Path(m.__file__))for m in (value_wireask,value_wirelearn,value_pricewire)])


@lru_cache(1)
def menus():
    cfg=spec();tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        m={};rows=[]
        for t in TASKS:
            if t not in eligible():continue
            g=MENU.parent/(t+'_programs.json')
            if not g.exists():publish(g,dict(cfg=cfg,task=t,model=options(t)))
            a=read(g);assert a['cfg']==cfg and a['task']==t
            h=m[t]=a['model'];v=listings(t)
            for k,r in h['options'].items():
                j=[h['forms'][i]for i in r]
                rows.append(dict(task=t,arm=k,actions=len(j),singles=sum(y<0 for x,y in j),
                   extra=sum(any(v['kind'][u]==NEW for u in p if u>=0)for p in j)))
            print(utc(),t,len(h['forms']),len(h['options'][BOTH]),round(monotonic()-tic,2),flush=True)
        publish(MENU,dict(cfg=cfg,m=m,signature=digest(m),summary=table(MENU.with_suffix('.csv'),rows),
                        seconds=monotonic()-tic,utc=utc()))
    h=read(MENU)
    assert h['cfg']==cfg and h['signature']==digest(h['m'])and h['summary']==sha(MENU.with_suffix('.csv'))
    return h['m']


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),len(menus()))

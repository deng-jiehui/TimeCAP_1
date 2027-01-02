"""Pre-book one real retrieval per date from shortlists of trial queries with no cost at drafting time."""
from value_crossoptions import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,eligible,aligned,archive,estimates,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,credit,witnesses,weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,infer,unique_int,
    BRIDGE,DIRECT,FALSE,REVERSE,FALLBACK,PLANS,indices,claims,forecast,ledger,flag,complete,
    LIVE,OUTCOMES,EXTRA,TITLE,TERMS,chosen,STATS,PAID,LEVELS,SCHEME,plan,interpreted,ISSUED,orders,
    TRIAL,DIRECT_DAY,PROPOSALS as INITIAL,AUTO,TARGET,QUERY,FULL,SIMPLE,GROUP,DAY,EVENT,SOURCE,BUDGET,CLASS,SINGLE,
    ONLY,DO,OPEN,FAVORITE,QUOTE,PRIOR_MAP,APPROVED,SEARCH_ONLY,LETTERS,LITERAL,DIRECT_READ,
    ALL_DIRECT,ACTED,booked as old_book,mechanical,limited,matched,costs,bids)
import value_crossoptions,value_crossledger,value_crosssearch,value_crossconfirm,value_crossdecode
from value_funnelaudit import ROOT,PROOF
from value_funnelask import CATALOG,ready,DEPTH,code
import value_funnelaudit,value_funnelask

STUDY='funnelstudy'
SHELF=ROOT/'booking'
PROPOSALS=SHELF/'candidates.json'
MEANING='described'
FREE='topic_only'
STATS_FREE='stats_only'
EARLIER='approval'
FIRST='first_draft'
UNLISTED='unpaid_old'
RAW='literal_hit'
PAIR='verbatim_rank'
SLOTS=(*SCHEME,TARGET,AUTO,FAVORITE,ONLY,SINGLE,TITLE,TERMS,MEANING,FREE,STATS_FREE,FIRST,UNLISTED,RAW,PAIR)
KEEP={FULL:FULL,SIMPLE:SIMPLE,EARLIER:BOTH}
OWN=(GROUP,DO,OPEN,ALL_DIRECT)
MATCH=(DAY,EVENT,SOURCE,BUDGET,CLASS,DIRECT_DAY)
BUY=(*SLOTS,*OWN,*MATCH)
SCANS=(REDACT,ALWAYS,FALSE,FALLBACK,REVERSE,DIRECT_READ,ACTED)
ARMS=(*BUY,*SCANS)
assert len(ARMS)==len(set(ARMS)) and set(KEEP).isdisjoint(ARMS)


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,FULL,SIMPLE,GROUP,DAY,BUDGET,CLASS,EVENT,SOURCE,REDACT,
                 AUTO,TARGET,QUERY,TITLE,TERMS,NO_TOPIC,NO_WORD,NEITHER,EARLIER,FIRST,UNLISTED,FREE]),
            QUERY+','+AUTO,TARGET+','+AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER]


def further():
    return [','.join([BOTH,SINGLE,ONLY,MEANING,RAW,FAVORITE,PAIR,STATS_FREE,DO,OPEN,ALWAYS,ACTED,
                DIRECT_READ,ALL_DIRECT,DIRECT_DAY,FALSE,FALLBACK,REVERSE,SHUFFLED,FLIPPED]),
            ','.join([FREE,STATS_FREE,FULL]),','.join([AUTO,FULL,STATS_FREE])]


def shortlist(h,d,r):
    j,k=r['who'],r['event']
    menu=r['menu']
    offered=menu.get('generated',[])
    assert len(set(offered))==len(offered)<=DEPTH
    arm=r['arm']
    out={arm:offered}
    if arm not in (BOTH,EXTRA):return out
    valid=np.flatnonzero(h['usable'][:,j,k])if min(j,k)>=0 else np.zeros(0,int)
    ordered=sorted(valid,key=lambda i:-h['mean'][i,j,k])
    out[AUTO if arm==EXTRA else TARGET]=ordered[:DEPTH]
    out[STATS_FREE if arm==EXTRA else FREE]=ordered
    if arm==BOTH:
        for key,tag in ((TITLE,'title'),(TERMS,'words'),(MEANING,'meaning'),(FIRST,'first')):
            out[key]=menu.get(tag,[])
        out[FAVORITE]=offered[:1]
        out[ONLY]=[i for i in offered if d['kind'][i]!=LIVE]
        out[SINGLE]=[i for i in offered if d['on'][i]==j]
        out[UNLISTED]=r['offered']
        out[RAW]=[i for i in offered if code(r['terms'],[d['keys'][i]])==0]
        out[PAIR]=ordered[:len(offered)]
    return out


def library(t):
    h=credit(t);d=archive(t);idx=indices(t)
    options={v:[]for v in SLOTS};traces=[]
    instances={tuple(x):i for i,x in enumerate(idx)}
    for r in ready():
        if r['t']!=t:continue
        j,k,n=r['who'],r['event'],r['slot']
        for arm,src in shortlist(h,d,r).items():
            assert len(set(src))==len(src)
            m=[instances[int(i),j,k]for i in src]
            options[arm].extend(m)
            traces.append(dict(task=t,arm=arm,slot=n,sources=list(map(int,src)),who=j,event=k,codes=m))
    for k,x in options.items():
        assert len({r['slot']for r in traces if r['arm']==k})==len(plan(t))
        options[k]=unique_int(x)
    assert set(options[BOTH])<=set(options[FREE])
    return dict(options=options,trace=traces,hash=digest(idx.tolist()))


def spec():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),initial=sha(INITIAL),
          tokens=sha(CATALOG),findings=sha(PROOF),base=sha(SUMMARY),paths=[sha(flag(k))for k in (BRIDGE,DIRECT)],
          trial=STUDY,arms=list(ARMS),previous=KEEP,tests=primary(),extra=further(),
          modules=[sha(Path(m.__file__))for m in (value_crossledger,value_crosssearch,value_crossoptions,
           value_funnelask,value_funnelaudit)])


@lru_cache(1)
def candidates():
    cfg=spec();tic=monotonic()
    if not PROPOSALS.exists():
        assert not (OUT/'frozen.json').exists()
        data={t:library(t)for t in TASKS if t in eligible()}
        rows=[v for d in data.values()for v in d['trace']]
        publish(PROPOSALS,dict(spec=cfg,data=data,checksum=digest(data),
            table=table(PROPOSALS.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    m=read(PROPOSALS)
    assert m['spec']==cfg and m['checksum']==digest(m['data'])
    return m['data']


def choose(t,s):
    z=prior(t,s);allow=possible(z);side=dict(ids=z['ids'],possible_mask=allow)
    if t not in eligible():return {k:np.full(len(allow),-1,int)for k in BUY}|side
    frame=candidates()[t];options=frame['options'];sheet=indices(t)
    assert frame['hash']==digest(sheet.tolist())
    p=z['p'].mean(0)
    a=ledger(t);b=ledger(t,DIRECT)
    assert max(a['end'].max(),b['end'].max())<z['times'].min()
    u,v=bids(a,p);x,y=bids(b,p)
    all_=list(range(len(sheet)))
    out={k:reserve(u,cols,allow)for k,cols in options.items()}
    q=out[BOTH]
    fee,what=costs(t,z['ix'],sheet)
    out[ALL_DIRECT]=reserve(x,options[BOTH],allow)
    out[GROUP]=reserve(u,limited(a,len(options[BOTH])),allow)
    out[DAY]=reserve_force(u,v,all_,q>=0)
    out[DO]=reserve_force(u,v,options[BOTH],allow)
    out[OPEN]=reserve_force(u,v,options[BOTH],np.ones_like(allow))
    for k in (CLASS,SOURCE,EVENT,BUDGET):out[k]=matched(sheet,q,u,v,fee,what,k)
    out[DIRECT_DAY]=matched(sheet,q,x,y,fee,what,DIRECT_DAY)
    assert set(out)==set(BUY)
    for k in MATCH:np.testing.assert_equal(out[k]>=0,q>=0)
    return out|side


def notice(s):return SHELF/s/'complete.json'


@lru_cache(2)
def freeze_orders(s):
    tic=monotonic();f=notice(s)
    candidates();cfg=spec()|dict(stage=s,menu=sha(PROPOSALS))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        keys={};rows=[]
        for t in TASKS:
            g=f.parent/(t+'.json');p=g.with_suffix('.npz')
            if not g.exists():
                z=choose(t,s);write_file(p,z)
                r=[dict(task=t,arm=k,n=len(z[k]),asked=int((z[k]>=0).sum()),
                          unique=len(np.unique(z[k][z[k]>=0])),possible=int(z['possible_mask'].sum()))for k in BUY]
                publish(g,dict(cfg=cfg,rows=r,sha=sha(p)))
            info=read(g);assert info['cfg']==cfg and info['sha']==sha(p)
            keys[t]=sha(g);rows+=info['rows']
            print(utc(),t,[(x['arm'],x['asked'])for x in info['rows']if x['arm']in(BOTH,FULL,AUTO,QUERY,TARGET)],flush=True)
        publish(f,dict(cfg=cfg,files=keys,stats=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    d=read(f);assert d['cfg']==cfg and d['stats']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(14)
def booked(t,s):
    g=notice(s).parent/(t+'.json');p=g.with_suffix('.npz')
    assert sha(g)==freeze_orders(s)['files'][t]and sha(p)==read(g)['sha']
    with np.load(p,allow_pickle=False)as d:a=dict(d)
    np.testing.assert_equal(a['ids'],prior(t,s)['ids'])
    return a


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('prepare',CLOSE,'review'))
    a=p.parse_args()
    if a.phase=='prepare':
        for t,m in candidates().items():print(t,{k:len(v)for k,v in m['options'].items()},flush=True)
    else:freeze_orders(a.phase)

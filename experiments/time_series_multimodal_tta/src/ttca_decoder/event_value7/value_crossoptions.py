"""Register exact ordered questions, independent automatic choices, and same-day substitution rules."""
from value_crossledger import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,estimates,inputs,regions,SPEC,combine,prior,
    TRAIN,EARLY,CLOSE,batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,run,credit,witnesses)
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,infer,unique_int)
import value_crosscredit,value_crossforecast,value_actionloss,value_assimilate,value_casereturn
import value_topicvalue,value_replyorder,value_purchases
from value_crossreader import (BRIDGE,DIRECT,FALSE,REVERSE,FALLBACK,PLANS,TICKET,STORE,TERMS,SIZE,
     indices,claims,slide,foundation,update,test_pair,matrix,forecast,spec as rules)
import value_crossreader
from value_crossledger import (ledger,flag,complete,PRESERVE)
from value_crosssearch import (LIVE,OUTCOMES,EXTRA,TITLE,TERMS,chosen,STATS,PAID,FINAL,executed,
      LEVELS,SCHEME,plan,OBSERVED,interpreted)
from value_crossdecode import ISSUED,decoded as orders
import value_crossdecode
import value_crossledger,value_crosssearch,value_crossproposal,value_crossconfirm,value_crossbind

TRIAL='crossreport'
SHELF=WORK/'policies'
PROPOSALS=SHELF/'candidates.json'
AUTO='stats_both'
TARGET='wrote_topic'
QUERY=EXTRA
FULL='independent'
SIMPLE='independent_plain'
GROUP='same_count'
DAY='same_day'
EVENT='keep_question'
SOURCE='keep_document'
BUDGET='delivery'
CLASS='same_type'
DIRECT_DAY='plain_auto_day'
SINGLE='same_subject'
ONLY='skip_observations'
DO='all_day'
OPEN='always_order'
FAVORITE='first_match'
QUOTE='exact_code'
PRIOR_MAP='previous_rank'
APPROVED='require_names'
SEARCH_ONLY='best_return'
LETTERS='letter_choice'
LITERAL='single_code'
DIRECT_READ='plain_same'
ALL_DIRECT='plain_agent'
ACTED='force_both'
SLOTS=(*OUTCOMES,TARGET,AUTO,FAVORITE,QUOTE,APPROVED,PRIOR_MAP,ONLY,SINGLE,SEARCH_ONLY,LETTERS,LITERAL)
OWN=(FULL,SIMPLE,GROUP,DO,OPEN,ALL_DIRECT)
MATCH=(DAY,EVENT,SOURCE,BUDGET,CLASS,DIRECT_DAY)
BUY=(*SLOTS,*OWN,*MATCH)
SCANS=(REDACT,ALWAYS,FALSE,FALLBACK,REVERSE,DIRECT_READ,ACTED)
ARMS=(*BUY,*SCANS)
assert len(ARMS)==len(set(ARMS))


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,FULL,SIMPLE,GROUP,DAY,BUDGET,CLASS,EVENT,SOURCE,REDACT,
                 AUTO,TARGET,QUERY,TITLE,TERMS,NO_TOPIC,NO_WORD,NEITHER]),
            QUERY+','+AUTO,TARGET+','+AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER]


def further():
    return [','.join([BOTH,SINGLE,ONLY,PRIOR_MAP,APPROVED,QUOTE,FAVORITE,SEARCH_ONLY,LETTERS,LITERAL,DO,OPEN,ALWAYS,ACTED,
                DIRECT_READ,ALL_DIRECT,DIRECT_DAY,FALSE,FALLBACK,REVERSE,SHUFFLED,FLIPPED]),
            ','.join([FULL,PRIMARY,SIMPLE]),SIMPLE+','+PRIMARY]


def mechanical(h,j,k):
    if min(j,k)<0:return -1
    candidates=np.flatnonzero(h['usable'][:,j,k])
    if not len(candidates):return -1
    return int(candidates[np.argmax(h['mean'][candidates,j,k])])


def library(t):
    h=credit(t);d=archive(t);idx=indices(t)
    options={v:[]for v in SLOTS};traces=[]
    instances={tuple(x):i for i,x in enumerate(idx)}
    def add(arm,slot,i,j,k):
        m=instances.get((i,j,k),-1)
        if m>=0:options[arm].append(m)
        traces.append(dict(task=t,arm=arm,slot=slot,source=i,who=j,event=k,code=m))
    for v in orders():
        if v['t']!=t:continue
        j,k,i,n=v['who'],v['event'],v['source'],v['slot']
        add(v['arm'],n,i,j,k)
        if v['arm']==BOTH:
            add(FAVORITE,n,v['offered'][0]if v['offered']else -1,j,k)
            add(LETTERS,n,v['earlier'],j,k)
            add(LITERAL,n,v['strict_choice'],j,k)
            best=max(v['offered'],key=lambda s:h['mean'][s,j,k],default=-1)
            add(SEARCH_ONLY,n,best,j,k)
            add(QUOTE,n,v['named']if v['supported']else -1,j,k)
            add(APPROVED,n,i if v['supported']and v['named']==i else -1,j,k)
            add(TARGET,n,mechanical(h,j,k),j,k)
            add(ONLY,n,i if i>=0 and d['kind'][i]!=LIVE else -1,j,k)
            add(SINGLE,n,i if i>=0 and d['on'][i]==j else -1,j,k)
        if v['arm']==EXTRA:add(AUTO,n,mechanical(h,j,k),j,k)
    for r in executed():
        if r['arm']==BOTH and r['t']==t:
            # An approximate reconstruction is only a failure diagnostic, never a confirmed request.
            add(PRIOR_MAP,r['slot'],r['source'],r['who'],r['event'])
    for k,x in options.items():
        assert sum(r['arm']==k for r in traces)==len(plan(t))
        options[k]=unique_int(x)
    return dict(options=options,trace=traces,hash=digest(idx.tolist()))


def spec():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),initial=sha(FINAL),
          result=sha(ISSUED),base=sha(SUMMARY),paths={k:sha(flag(k))for k in PRESERVE},trial=TRIAL,
          arms=list(ARMS),tests=primary(),extra=further(),modules=[sha(Path(m.__file__))for m in
             (value_crossledger,value_crosssearch,value_crossproposal,value_crossconfirm,value_crossbind,value_crossdecode,
              value_replyorder,value_purchases,value_crossreader)])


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


def costs(t,ix,actions):
    # Only timing and recording fees are visible at this point. No actual individual values or scores.
    d=archive(t);k=aligned(t,ix);assert (k>=0).all()
    j=actions[:,0]
    return np.where(d['first'][k[:,None],j],d['bill'][k[:,None],j],0),d['kind'][j]


def bids(d,p):
    score=ask_price(d,p,d['cal'])
    _,fallback=value(d['gain'],d['delta'],d['active'],weights(p,d['cal']))
    return score,np.where(d['active'].sum(0)[None]>=ENOUGH,fallback,-np.inf)


def matched(actions,initial,score,backup,fee,kind,arm):
    q=np.full_like(initial,-1)
    rows=np.flatnonzero(initial>=0)
    if not len(rows):return q
    col=initial[rows]
    mask=(fee[rows]==fee[rows,col,None])
    if arm==CLASS:mask&=kind[None]==kind[col,None]
    elif arm==SOURCE:mask&=(actions[:,0][None]==actions[col,0,None])
    elif arm==EVENT:mask&=(actions[None,:,1:]==actions[col,None,1:]).all(-1)
    else:assert arm in (BUDGET,DIRECT_DAY)
    assert mask[np.arange(len(rows)),col].all()
    # Keep a matching candidate even if every usable score is zero.
    alt=np.where(np.isfinite(backup[rows]),backup[rows],-np.finfo(float).max)
    s=np.where(mask,score[rows],-np.inf)
    b=np.where(mask,alt,-np.inf)
    chosen_=np.where(s.max(1)>0.,s.argmax(1),b.argmax(1))
    assert mask[np.arange(len(rows)),chosen_].all()
    np.testing.assert_equal(fee[rows,chosen_],fee[rows,col])
    q[rows]=chosen_
    return q


def limited(d,k):
    # Time-invariant rank uses only the earlier training ledger. Never inspect a calibration prediction.
    if k==0:return []
    gain=d['gain'].sum(0);net=d['delta'].sum(0)
    ok=(d['active'].sum(0)>=ENOUGH)&(gain>PREMIUM)&(net>=-1.e-9)
    return np.lexsort((np.arange(len(gain)),-net,-gain,~ok))[:k].tolist()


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
    out[FULL]=reserve(u,all_,allow)
    out[ALL_DIRECT]=reserve(x,options[BOTH],allow)
    out[SIMPLE]=reserve(x,all_,allow)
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

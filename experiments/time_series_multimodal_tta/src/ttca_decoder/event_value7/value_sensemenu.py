"""Rank the same typed receipts according to topic and query. Preserve failed and declined drafts."""
from value_eventsense import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,SECTION,INPUT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,LOW,SYSTEM as PAST,DIRECTIONS,curriculum,CLOSE,TRAIN,eligible,prior,combine,indices,
    subset_,batches,pay,accepted,bids,possible,reserve,reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,
    RIDGE,SUPPORT_MIN,incidence,program,evidence,purchase,values,full)
import value_eventsense as source
from value_wirelearn import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
      mark,freeze,result,pick,review_calibration,evaluate,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,PAID,HIDDEN,MOVED)

from value_sensepay import PREPARED,opportunities,ledger,replay
from value_senseask import (MAIN,SIGN,NEAR,subjects,history,search,strength,phrase,matrix)
import value_sensepay as payback
import value_senseask as searcher

TRIAL='sensereplay'
MENU=SECTION/'plans.json'
AUTO='numeric_pair'
TARGET='authored_header'
QUERY=EXTRA
WIDE='automatic'
PRIMARY_ONLY='nearest'
NO_WEIGHT='no_ranking'
NO_KEYWORDS='original_terms'
NO_SIGN='learn_sign'
EXTEND='full_lookup'
ALL_ISSUES='any_direction'
HOLD='topic_numeric_sign'
MATCH_TOPIC='same_title_auto'
RANK_FIRST='rank_first'
OTHER='opposite'
FIRSTS=(*SCHEME,AUTO,TARGET,WIDE,PRIMARY_ONLY,NO_WEIGHT,NO_KEYWORDS,NO_SIGN,EXTEND,ALL_ISSUES,HOLD,RANK_FIRST)
WEIGHT='reciprocal_rank'


def sorted_numeric(t,v):
    z=strength(t,v)
    return sorted(v['choices'],key=lambda j:-float(z[j].max()))


def chosen(t,v,ordering,mode):
    if not ordering:return []
    slots=matrix(t,v['a'],v['b'])
    if mode=='by_field':
        d=strength(t,v)
        return [int(slots[j,d[j].argmax()])for j in ordering]
    if mode=='both':return [int(k)for j in ordering for k in slots[j]]
    direction=DIRECTIONS.index(mode)
    return [int(slots[j,direction])for j in ordering]


def rank_actions(t,v,arm):
    if arm in (TARGET,AUTO):return chosen(t,v,sorted_numeric(t,v),'by_field')
    if arm==HOLD:return chosen(t,v,v['choices'],'by_field')
    if not v['order']:return []
    d=v['direction'];words=v['order']
    if arm==EXTEND:words=search(t,TEXT,v['keywords'])
    if arm==NO_KEYWORDS:words=v['choices']
    if arm==NO_SIGN:d='by_field'
    if arm==ALL_ISSUES:d='both'
    a=chosen(t,v,words,d)
    if arm==PRIMARY_ONLY:return a[:1]
    return a


def pool(total,rows):
    # Keep the strongest retrieval rank. Repeating a topic cannot buy multiple votes.
    benefit=np.zeros(total);origin=np.full(total,-1,int)
    for v in rows:
        for j,u in enumerate(v['codes']):
            assert 0<=u<total
            depth=j//2 if v['method']==ALL_ISSUES else j
            gain=1. if v['method']==NO_WEIGHT else 1./(1.+depth)
            if gain>benefit[u]:
                origin[u]=v['slot'];benefit[u]=gain
    return dict(value=benefit.tolist(),first=origin.tolist(),included=np.flatnonzero(benefit).tolist())


def options(t):
    model=curriculum()[t];count=len(model['actions'])
    rows=[]
    for v in subjects(TEXT):
        if v['t']!=t:continue
        kinds=[v['arm']]
        if v['arm']==QUERY:kinds.append(AUTO)
        if v['arm']==BOTH:
            kinds.extend((TARGET,PRIMARY_ONLY,NO_WEIGHT,NO_KEYWORDS,NO_SIGN,EXTEND,ALL_ISSUES,HOLD))
        for k in kinds:
            u=rank_actions(t,v,k)
            rows.append(dict(slot=v['slot'],method=k,codes=u))
            if k==v['arm']:
                assert (u[0]if u else -1)==v['selected']
            if k==AUTO:rows.append(dict(slot=v['slot'],method=RANK_FIRST,codes=u[:1]))
    menus={k:pool(count,[v for v in rows if v['method']==k])for k in FIRSTS}
    menus[WIDE]=dict(value=[1.]*count,first=[-1]*count,included=list(range(count)))
    return dict(plans=menus,lookup=rows,through=model['through'])


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),catalogue=sha(PAST),
         query=sha(SIGN),topics=sha(MAIN),decay=WEIGHT,depth=NEAR,arms=list(FIRSTS),
         parents=[sha(Path(m.__file__))for m in (source,searcher)])


@lru_cache(1)
def menus():
    cfg=spec();tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        data={};records=[]
        for t in TASKS:
            if t not in eligible():continue
            m=data[t]=options(t)
            for k,v in m['plans'].items():
                i=v['included']
                receipts=[curriculum()[t]['actions'][u]['measure']for u in i]
                records.append(dict(task=t,arm=k,actions=len(i),fields=len(set(receipts))))
        publish(MENU,dict(settings=cfg,plans=data,digest=digest(data),catalogue=table(MENU.with_suffix('.csv'),records),
                  utc=utc(),seconds=monotonic()-tic))
    info=read(MENU);assert info['settings']==cfg and info['digest']==digest(info['plans'])
    assert info['catalogue']==sha(MENU.with_suffix('.csv'))
    return info['plans']


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),len(menus()))

"""At most one search per forecast. Ranking is decided before access to current readings."""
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

from value_sensemenu import (TRIAL,MENU,AUTO,TARGET,QUERY,WIDE,PRIMARY_ONLY,NO_WEIGHT,NO_KEYWORDS,
    NO_SIGN,EXTEND,ALL_ISSUES,HOLD,MATCH_TOPIC,RANK_FIRST,OTHER,FIRSTS,menus)
import value_sensemenu as offers

RESERVATIONS=SECTION/'dates'
MATCH='exact_receipt'
DAY='same_day'
ONE='same_proposal'
SAME_WORDS='same_field'
OPPOSITE='reverse_direction'
ALT='same_topic'
FORCE='always_pay'
LOOSE='any_opportunity'
NO_RETAIN='price_all'
HIST='without_search_terms'
HINT='same_reporters'
SPECIAL=(MATCH,DAY,ONE,SAME_WORDS,OPPOSITE,ALT,FORCE,LOOSE,NO_RETAIN,HIST,HINT)
ASSIGNED=(*FIRSTS,*SPECIAL)
ARMS=(*ASSIGNED,ALWAYS,REDACT)


def best(scores,ids,spare=None):
    if not len(ids):return -1
    y=scores[ids]
    if y.max()<=0 and spare is not None:y=spare[ids]
    return int(ids[np.argmax(y)])


def costs(v,i,m,measure,order,local):
    # Catalogue metadata (publication, fees and count) may only enter this diagnostic.
    same=order.copy();close=order.copy();length=len(m)
    for j in np.flatnonzero(order>=0):
        offered=local[j]>0.
        options=np.flatnonzero(offered)
        a=measure[order[j]];asks=np.zeros((1,length),bool)
        asks[0,measure[options]]=True
        meta=source.selected(v,i[j:j+1],asks,m)
        bill=meta['bill'][0];n=meta['count'][0]
        sel=(bill==bill[a])&(n==n[a])
        matches=options[sel[measure[options]]]
        assert order[j]in matches
        same[j]=best(local[j],matches)
        who=v['issuer'][meta['ticket'][0]]
        fields=np.flatnonzero(meta['ticket'][0])
        key={u:p for u,p in zip(fields,who)}
        def issuers(k):return {key[q]for q in m[k]['idx']if q in key}
        existing=issuers(a)
        equivalent=np.array([g for g in matches if issuers(measure[g])==existing],int)
        assert order[j]in equivalent
        close[j]=best(local[j],equivalent)
    return same,close


def query(t,z):
    n=len(z['ids'])
    if t not in eligible():
        return dict(ids=z['ids'],reachable=np.zeros(n,bool))|{k:np.full(n,-1,int)for k in ASSIGNED}
    d=curriculum()[t];plan=menus()[t];h=ledger(t)
    assert d['through']<h['times'].min()and h['end'].max()<z['times'].min()
    rules=d['actions'];measure=np.array([r['measure']for r in rules],int)
    can=opportunities(z,rules)
    p=z['p'].mean(0)
    price,second=bids(h,p)
    raw,_=bids(dict(gain=h['raw_gain'],delta=h['raw_net'],active=h['signal'],cal=h['cal']),p)
    local=np.where(can,price,0.);each=np.ones(n,bool)
    q={}
    for k,v in plan['plans'].items():
        weight=np.array(v['value'])
        q[k]=reserve(local*weight,v['included'],each)
    v=plan['plans'][BOTH];allowed=v['included'];w=np.asarray(v['value'])
    main=q[BOTH]
    q[LOOSE]=reserve(price*w,allowed,each)
    q[FORCE]=reserve_force(local*w,second,allowed,each)if allowed else np.full(n,-1,int)
    q[NO_RETAIN]=reserve(raw*can*w,allowed,each)
    q[DAY]=reserve(local,plan['plans'][WIDE]['included'],main>=0)
    q[MATCH],q[HINT]=costs(archive(t),indices(t,z),d['fields'],measure,main,local)
    np.testing.assert_equal(main>=0,q[DAY]>=0)
    q.update({k:main.copy()for k in (ONE,SAME_WORDS,OPPOSITE,ALT,HIST)})
    slots={(r['method'],r['slot']):r['codes']for r in plan['lookup']}
    for i in np.flatnonzero(main>=0):
        j=main[i];s=v['first'][j];r=rules[j];assert j in slots[BOTH,s]
        jj=matrix(t,r['a'],r['b'])[r['measure']]
        assert j in jj
        q[SAME_WORDS][i]=best(local[i],jj,second[i])
        q[OPPOSITE][i]=int(jj[0]if jj[1]==j else jj[1])
        q[ONE][i]=slots[BOTH,s][0]
        q[ALT][i]=best(local[i],slots[TARGET,s],second[i])
        q[HIST][i]=best(local[i],slots[NO_KEYWORDS,s],second[i])
    assert set(q)==set(ASSIGNED)
    for k in (DAY,MATCH,HINT,ONE,SAME_WORDS,OPPOSITE,ALT,HIST):
        np.testing.assert_equal(q[k]>=0,main>=0)
    for k in (*FIRSTS,DAY,MATCH,HINT):
        j=np.flatnonzero(q[k]>=0)
        assert can[j,q[k][j]].all()and (price[j,q[k][j]]>0).all()
    return q|dict(ids=z['ids'],reachable=can.any(1))


def spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),actions=sha(MENU),through=sha(PREPARED),
          stage=s,names=list(ASSIGNED),minimum=ENOUGH,fee=PREMIUM,precision=TOL,cap=MAXIMUM,
          dependencies=[sha(Path(m.__file__))for m in (offers,payback,searcher,source)])


def note(s):return RESERVATIONS/s/'complete.json'


@lru_cache(2)
def execute(s):
    cfg=spec(s);f=note(s);tic=monotonic()
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};rows=[]
        for t in TASKS:
            g=f.parent/(t+'.json');p=g.with_suffix('.npz')
            if not g.exists():
                z=prior(t,s);d=query(t,z)
                r=[]
                for k in ASSIGNED:
                    ids=d[k][d[k]>=0]
                    names=[curriculum()[t]['actions'][j]['measure']for j in ids]
                    r.append(dict(task=t,arm=k,booked=len(ids),available=int(d['reachable'].sum()),
                        policies=len(set(ids)),fields=len(set(names))))
                write_file(p,d);publish(g,dict(config=cfg,orders=r,file=sha(p)))
            h=read(g)
            assert cfg==h['config']and h['file']==sha(p)
            files[t]=sha(g);rows+=h['orders']
            print(utc(),t,[(r['arm'],r['booked'])for r in h['orders']if r['arm']in (BOTH,WIDE,AUTO,
                 QUERY,TARGET,PRIMARY_ONLY)],flush=True)
        publish(f,dict(cfg=cfg,files=files,rows=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
    v=read(f);assert v['cfg']==cfg and v['rows']==sha(f.with_suffix('.csv'))
    return v


def orders(t,s):
    f=note(s).parent/(t+'.json');p=f.with_suffix('.npz')
    assert execute(s)['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:return dict(a)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),execute(p.parse_args().stage)['seconds'])

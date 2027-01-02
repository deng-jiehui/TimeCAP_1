"""Oppose verified natural queries with a direct lookup of the same contract and a numerical buyer."""
from value_queryscope import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,Counter,base,DIRECTIONS,FOLDER,LIBRARY,CATALOG,
    FIT,RECEIPT,fit,data,menu,tally,codes,old,last,eligible,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,
    PAID,HIDDEN,MOVED,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,ENOUGH,PREMIUM,MAXIMUM,TOL,
    CLOSE,TRAIN,prior,combine,indices,subset_,pay,accepted,bids,possible,reserve,reserve_force,
    amounts,incidence,program,values,opportunities,source,PRIMARY,PRIOR,ALWAYS,REDACT,
    mark,freeze,result,pick,review_calibration,evaluate,transition,inventory,new,STORED,MORE)
from value_queryreceipt import (MAIN,SIGN,PROPOSED,FINISHED,CORRECT,UNSEEN,final,score,physical_ids,
    index,institutions,planner,plan)
from collections import defaultdict
import value_queryscope as scope
import value_queryreceipt as catalog
import value_twinorders as oldprice
import value_senseorders as baseline

TRIAL='verifiedqueries'
MENU=FOLDER/'nominations.json'
AUTO='numeric_pair'
TARGET='authored_header'
QUERY=EXTRA
WIDE='automatic'
IMPLICIT='no_repair'
NO_FEEDBACK='blind_repair'
OFFER='direct_contract'
UNGROUNDED='use_nearest'
UNSCOPED='no_source_constraint'
DRAFT='topic_alone'
MISSING='no_new_sources'
EXTENDED='any_within_service'
NUMERIC_ONLY='all_old'
FULL_REACH='any_opportunity'
OVERALL='all_dates'
HYBRID='automatic_fallback'
RAW='direct'
FORCE='always_pay'
MATCH=baseline.MATCH
HINT=baseline.HINT
DAY=baseline.DAY
WITHIN='service_day'
SAME='same_measure'
REVERSE='reverse_direction'
FIXED='same_claim_no_repair'
FIRSTS=(*SCHEME,AUTO,TARGET,WIDE,IMPLICIT,NO_FEEDBACK,OFFER,UNGROUNDED,UNSCOPED,DRAFT,
             MISSING,EXTENDED,NUMERIC_ONLY)
EXTRAS=(MATCH,HINT,DAY,WITHIN,SAME,REVERSE,FULL_REACH,OVERALL,HYBRID,RAW,FORCE,FIXED)
ASSIGNED=(*FIRSTS,*EXTRAS)
ARMS=(*ASSIGNED,ALWAYS,REDACT)
RESERVATIONS=FOLDER/'reservations'


def matched(v,version=CORRECT):
    key=version+'_success'
    if not v[key]:return -1
    assert v['intended']>=0 and v['proposed']==v[version+'_match']
    return int(v['intended'])


def direct(v,used):
    d=planner.archive(v['t'],v)
    n=v['service']
    if n<0:return -1
    chosen=score(v['t'],d[n])
    # A duplicate nomination has no extra value. For a repeated service take the next eligible measurement.
    for j in chosen:
        if j not in used:return j
    return -1


def conditional(t,v,i):
    # Diagnostic only. Do not force an ineligible condition to become tradable.
    if i<0:return -1
    q=codes(t,v['a'],v['b'])[i]
    ok=tally(t)['paid'][q]
    if not ok.any():return -1
    return score(t,q[ok].tolist())[0]


def options(t):
    m=menu(t)
    groups={k:set()for k in FIRSTS}
    shelf={};rows=[]
    for v in final():
        if v['t']!=t:continue
        arm=v['arm'];j=v['intended'];s=v['slot']
        sel=matched(v)
        if sel>=0:groups[arm].add(sel)
        if arm not in (BOTH,QUERY):continue
        k=TARGET if arm==BOTH else AUTO
        u=direct(v,groups[k])
        if u>=0:groups[k].add(u)
        if arm==QUERY:continue
        if sel>=0:
            assert m['actions'][sel]['measure']in physical_ids(t,v['service'])
            shelf.setdefault(str(sel),[]).append(s)
            if m['actions'][sel]['table']==STORED:groups[MISSING].add(sel)
        if v['service']>=0:
            groups[EXTENDED].update(planner.archive(t,v)[v['service']])
            z=conditional(t,v,v['initial_topic'])
            if z>=0:groups[DRAFT].add(z)
        if j>=0:
            groups[OFFER].add(j)
            if v['valid']:groups[IMPLICIT].add(j)
            if matched(v,UNSEEN)>=0:groups[NO_FEEDBACK].add(j)
            if v[CORRECT+'_unrestricted']==v['proposed']:groups[UNSCOPED].add(j)
            # Without validation, a wrong field in the right family could be executed with the same sign.
            k=codes(t,v['a'],v['b'])[v['first'],DIRECTIONS.index(m['actions'][j]['direction'])]
            if tally(t)['paid'][k]:groups[UNGROUNDED].add(int(k))
        rows.append(dict(slot=s,contract=v['service'],code=j,assigned=sel,automatic=u,before=v['valid']))
    groups[WIDE]=set(np.flatnonzero(tally(t)['paid']).tolist())
    groups[NUMERIC_ONLY]={j for j in groups[WIDE]if m['actions'][j]['table']==STORED}
    assert groups[IMPLICIT]<=groups[BOTH]<=groups[OFFER]
    assert groups[BOTH]<=groups[EXTENDED]
    assert all(ids<=groups[WIDE]for ids in groups.values())
    return dict(arms={k:sorted(v)for k,v in groups.items()},origin=shelf,ledger=rows)


@lru_cache(1)
def nominations():
    f=MENU;tic=monotonic()
    cfg=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),terms=sha(FINISHED),
          training=sha(RECEIPT),arms=list(FIRSTS),
          versions=[sha(Path(a.__file__))for a in (scope,planner,catalog,oldprice,baseline)])
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        records={t:options(t)for t in TASKS if t in eligible()}
        publish(f,dict(spec=cfg,records=records,key=digest(records),utc=utc(),seconds=monotonic()-tic))
    g=read(f)
    # Old proposals were sealed before receipt matching required the concatenated field labels.
    # Accept only this exact pre-fix manifest, with identical dependencies and a full nomination check.
    if g['spec']!=cfg:
        assert sha(f)=='36f87876bebdd8671afff39c5b3f86e7307dbd0e5c71f31b0fd7bfa67ba8699c'
        prior_version='2bfae3cbc8573cece0f3e4927ff6b0e0bf5a75673cc284fd90575d0c82dab954'
        assert g['spec']==(cfg|dict(code=prior_version))
        assert g['records']=={t:options(t)for t in TASKS if t in eligible()}
    assert g['key']==digest(g['records'])
    return g['records']


@lru_cache(6)
def panels(t):
    a,b=scope.archive(t),new(t)
    np.testing.assert_equal(a['time'],b['time'])
    v=dict(time=a['time'],issuer=np.r_[a['issuer'],b['issuer']+a['issuer'].max()+1])
    for k in inventory.COLUMNS:v[k]=np.column_stack((a[k],b[k]))
    v['field']=np.concatenate((a['field'],b['field']))
    assert len(v['field'])==len(v['issuer'])==v['x'].shape[1]
    fields=[]
    for h in menu(t)['fields']:
        j=int(len(a['issuer'])if h['table']==MORE else 0)
        fields.append(h|dict(idx=[i+j for i in h['idx']]))
        d=b if h['table']==MORE else a
        assert np.all(d['field'][h['idx']]==h['metric'])
    return v,fields


def control(t,scores,backup,order):
    m=menu(t)
    service=np.array([m['fields'][r['measure']]['category']for r in m['actions']])
    ans={k:order.copy()for k in (WITHIN,SAME,REVERSE)}
    for i in np.flatnonzero(order>=0):
        j=order[i]
        r=m['actions'][j];u=codes(t,r['a'],r['b'])[r['measure']]
        options=np.flatnonzero((service==service[j])&(scores[i]>0))
        assert j in options and j in u
        ans[WITHIN][i]=baseline.best(scores[i],options)
        ans[SAME][i]=baseline.best(scores[i],u,backup[i])
        ans[REVERSE][i]=int(u[0]if u[1]==j else u[1])
    return ans


def query(t,z):
    n=len(z['ids'])
    if t not in eligible():
        return dict(ids=z['ids'],reachable=np.zeros(n,bool))|{k:np.full(n,-1,int)for k in ASSIGNED}
    d=menu(t);book=nominations()[t]['arms'];_,h=data(t)
    assert d['through']<h['times'].min()and h['end'].max()<z['times'].min()
    rules=d['actions'];measure=np.array([r['measure']for r in rules],int)
    can=opportunities(z,rules)
    p=z['p'].mean(0)
    utility,second=last.price(h,p)
    raw,_=last.price(h,p,direct=True)
    total,_=last.price(h,p,matched=False)
    local=np.where(can,utility,0.);each=np.ones(n,bool)
    assert not np.any(local[:,~tally(t)['paid']])
    q={k:reserve(local,ids,each)for k,ids in book.items()}
    allowed=book[BOTH];main=q[BOTH]
    q[FULL_REACH]=reserve(utility,allowed,each)
    q[FORCE]=reserve_force(local,second,allowed,each)if allowed else np.full(n,-1,int)
    q[RAW]=reserve(raw*can,allowed,each)
    q[OVERALL]=reserve(total*can,allowed,each)
    q[HYBRID]=np.where(main>=0,main,q[WIDE])
    q[DAY]=reserve(local,book[WIDE],main>=0)
    v,fields=panels(t)
    q[MATCH],q[HINT]=baseline.costs(v,indices(t,z),fields,measure,main,local)
    q.update(control(t,local,second,main))
    q[FIXED]=np.where(np.isin(main,book[IMPLICIT]),main,-1)
    assert set(q)==set(ASSIGNED)
    for k in (DAY,MATCH,HINT,WITHIN,SAME,REVERSE):
        np.testing.assert_equal(q[k]>=0,main>=0)
    for k in (*FIRSTS,DAY,MATCH,HINT,WITHIN,SAME,HYBRID):
        j=np.flatnonzero(q[k]>=0)
        assert can[j,q[k][j]].all()and (utility[j,q[k][j]]>0).all()
    return q|dict(ids=z['ids'],reachable=can.any(1))


def spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),actions=sha(MENU),through=sha(RECEIPT),
          stage=s,names=list(ASSIGNED),minimum=ENOUGH,fee=PREMIUM,precision=TOL,cap=MAXIMUM,
          dependencies=[sha(Path(m.__file__))for m in (scope,inventory,oldprice,planner,catalog,source,baseline)])


def note(s):return RESERVATIONS/s/'complete.json'


@lru_cache(2)
def execute(s):
    nominations();cfg=spec(s);f=note(s);tic=monotonic()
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
                    names=[menu(t)['actions'][j]['measure']for j in ids]
                    r.append(dict(task=t,arm=k,booked=len(ids),available=int(d['reachable'].sum()),
                        policies=len(set(ids)),fields=len(set(names))))
                write_file(p,d);publish(g,dict(config=cfg,orders=r,file=sha(p)))
            h=read(g)
            assert cfg==h['config']and h['file']==sha(p)
            files[t]=sha(g);rows+=h['orders']
            print(utc(),t,[(r['arm'],r['booked'])for r in h['orders']if r['arm']in (BOTH,WIDE,AUTO,
                 QUERY,TARGET,IMPLICIT)],flush=True)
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

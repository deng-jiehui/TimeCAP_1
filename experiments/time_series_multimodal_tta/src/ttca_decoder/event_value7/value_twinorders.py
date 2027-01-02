"""Selective queries based on counterexamples. Reserve without reading any current measurement."""
from value_twincases import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,ROOT,BANK,archive,Counter,base,DIRECTIONS,curriculum,
    CLOSE,TRAIN,eligible,prior,combine,indices,subset_,batches,pay,accepted,bids,possible,reserve,
    reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,RIDGE,SUPPORT_MIN,incidence,program,purchase,values,
    full,opportunities,source,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
    mark,freeze,result,pick,review_calibration,evaluate,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,PAID,
    HIDDEN,MOVED,FIT,ledger,snapshot,transition)
from value_twinask import (MAIN,SIGN,NEAR,subjects,direction_score,matrix)
import value_twincases as replay
import value_twinask as writers
import value_sensemenu as first
import value_senseorders as former

TRIAL='twinquestions'
MENU=ROOT/'catalogue.json'
AUTO='numeric_pair'
TARGET='authored_header'
QUERY=EXTRA
WIDE='automatic'
ONLY='nearest'
NO_RANK='no_ranking'
SINGLE='no_exclusion'
NO_REWRITE='no_rewrite'
BOTH_SIGNS='both_directions'
PAST='old_questions'
SIGNLESS='numeric_direction'
FULL='agreement_auto'
OVERALL='all_dates'
AFFIRM='require_corroboration'
RAW='direct'
MATCH=former.MATCH
HINT=former.HINT
DAY=former.DAY
ONE='same_proposal'
SAME='same_measure'
REVERSE='reverse_direction'
REMOVE='word_only_fixed'
KEEP='no_terms_fixed'
FORCE='always_pay'
LOOSE='any_opportunity'
FIRSTS=(*SCHEME,AUTO,TARGET,WIDE,ONLY,NO_RANK,SINGLE,NO_REWRITE,BOTH_SIGNS,SIGNLESS)
EXTRA_=(MATCH,HINT,DAY,ONE,SAME,REVERSE,REMOVE,KEEP,FORCE,LOOSE,FULL,OVERALL,AFFIRM,PAST,RAW)
ASSIGNED=(*FIRSTS,*EXTRA_)
ARMS=(*ASSIGNED,ALWAYS,REDACT)
RESERVATIONS=ROOT/'reservations'


def rank(t,r,which):
    method=r['arm']
    choices=r['choices']
    option=matrix(t,r['a'],r['b'])
    if which in (AUTO,TARGET):
        score=direction_score(t,r)
        return [int(option[i,int(score[i]<0)])for i in choices]
    if not r['order']:return []
    options=r['single']if which==SINGLE else choices if which==NO_REWRITE else r['order']
    if which==SIGNLESS:
        score=direction_score(t,r)
        return [int(option[i,int(score[i]<0)])for i in options]
    if which==BOTH_SIGNS:return option[options].ravel().tolist()
    i=DIRECTIONS.index(r['direction'])
    codes=option[options,i].tolist()
    return codes[:1]if which==ONLY else codes


def labelled(rows,n,arms):
    values=np.zeros(n);slot=np.full(n,-1,int)
    for row in rows:
        if row['method']!=arms:continue
        for j,code in enumerate(row['codes']):
            depth=j//2 if arms==BOTH_SIGNS else j
            score=1. if arms==NO_RANK else 1./(1.+depth)
            if score>values[code]:
                values[code]=score;slot[code]=row['slot']
    return dict(value=values.tolist(),first=slot.tolist(),included=np.flatnonzero(values).tolist())


def build(t):
    model=curriculum()[t];n=len(model['actions'])
    rows=[]
    for r in subjects(TEXT):
        if r['t']!=t:continue
        kinds=[r['arm']]
        if r['arm']==QUERY:kinds.append(AUTO)
        if r['arm']==BOTH:kinds.extend((TARGET,ONLY,NO_RANK,SINGLE,NO_REWRITE,BOTH_SIGNS,SIGNLESS))
        for name in kinds:
            codes=rank(t,r,name)
            if name==r['arm']:assert (codes[0]if codes else -1)==r['selected']
            rows.append(dict(slot=r['slot'],method=name,codes=codes))
    plans={k:labelled(rows,n,k)for k in FIRSTS}
    plans[WIDE]=dict(value=[1.]*n,first=[-1]*n,included=list(range(n)))
    return dict(plans=plans,lookup=rows,through=model['through'])


@lru_cache(1)
def menus():
    f=MENU;tic=monotonic()
    spec=dict(source=sha(Path(__file__)),main=sha(MAIN),sign=sha(SIGN),fit=sha(FIT),seed=SEED,
               choices=NEAR,items=list(FIRSTS),prior=sha(first.MENU),writer=sha(Path(writers.__file__)))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        catalog={t:build(t)for t in curriculum()}
        publish(f,dict(spec=spec,options=catalog,key=digest(catalog),utc=utc(),seconds=monotonic()-tic))
    g=read(f);assert g['spec']==spec and g['key']==digest(g['options'])
    return g['options']


def price(h,p,direct=False,matched=True):
    m=h['can']if matched else np.ones_like(h['can'])
    d=dict(gain=(h['raw_gain']if direct else h['gain'])*m,delta=(h['raw_net']if direct else h['delta'])*m,
           active=h['signal']if direct else h['active'],cal=h['cal'])
    return bids(d,p)


def alternatives(main,t,local,second,plan):
    out={k:main.copy()for k in (ONE,SAME,REVERSE,REMOVE,KEEP)}
    slots={(r['method'],r['slot']):r['codes']for r in plan['lookup']}
    rules=curriculum()[t]['actions']
    for i in np.flatnonzero(main>=0):
        j=main[i];s=plan['plans'][BOTH]['first'][j]
        assert j in slots[BOTH,s]
        r=rules[j]
        possible_=matrix(t,r['a'],r['b'])[r['measure']]
        assert j in possible_
        out[SAME][i]=former.best(local[i],possible_,second[i])
        out[REVERSE][i]=int(possible_[0]if possible_[1]==j else possible_[1])
        out[ONE][i]=slots[BOTH,s][0]
        assert slots[SINGLE,s]and slots[NO_REWRITE,s]
        out[REMOVE][i]=former.best(local[i],slots[SINGLE,s],second[i])
        out[KEEP][i]=former.best(local[i],slots[NO_REWRITE,s],second[i])
    return out


def agreement(t):
    x=snapshot(t)
    return (np.array(x['first']['concordance'])>0)&(np.array(x['next']['concordance'])>0)


def query(t,z):
    n=len(z['ids'])
    if t not in eligible():
        return dict(ids=z['ids'],reachable=np.zeros(n,bool))|{k:np.full(n,-1,int)for k in ASSIGNED}
    d=curriculum()[t];plan=menus()[t];h=ledger(t)
    assert d['through']<h['times'].min()and h['end'].max()<z['times'].min()
    assert snapshot(t)['latest']<h['times'].min()
    rules=d['actions'];measure=np.array([r['measure']for r in rules],int)
    can=opportunities(z,rules)
    p=z['p'].mean(0)
    utility,second=price(h,p)
    raw,_=price(h,p,direct=True)
    total,_=price(h,p,matched=False)
    local=np.where(can,utility,0.);each=np.ones(n,bool)
    q={}
    for k,v in plan['plans'].items():
        q[k]=reserve(local*np.asarray(v['value']),v['included'],each)
    v=plan['plans'][BOTH];allowed=v['included'];w=np.asarray(v['value'])
    main=q[BOTH]
    q[LOOSE]=reserve(utility*w,allowed,each)
    q[FORCE]=reserve_force(local*w,second,allowed,each)if allowed else np.full(n,-1,int)
    q[RAW]=reserve(raw*can*w,allowed,each)
    q[OVERALL]=reserve(total*can*w,allowed,each)
    q[AFFIRM]=reserve(local*w*agreement(t),allowed,each)
    general=plan['plans'][WIDE]['included']
    q[FULL]=reserve(local*agreement(t),general,each)
    u=first.menus()[t]['plans'][BOTH]
    q[PAST]=reserve(local*np.asarray(u['value']),u['included'],each)
    q[DAY]=reserve(local,general,main>=0)
    q[MATCH],q[HINT]=former.costs(archive(t),indices(t,z),d['fields'],measure,main,local)
    q.update(alternatives(main,t,local,second,plan))
    assert set(q)==set(ASSIGNED)
    for k in (DAY,MATCH,HINT,ONE,SAME,REVERSE,REMOVE,KEEP):
        np.testing.assert_equal(q[k]>=0,main>=0)
    for k in (*FIRSTS,DAY,MATCH,HINT,RAW,OVERALL,AFFIRM,PAST,FULL):
        j=np.flatnonzero(q[k]>=0)
        assert can[j,q[k][j]].all()
        if k not in (RAW,OVERALL):assert (utility[j,q[k][j]]>0).all()
    return q|dict(ids=z['ids'],reachable=can.any(1))


def spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),actions=sha(MENU),through=sha(FIT),
          stage=s,names=list(ASSIGNED),minimum=ENOUGH,fee=PREMIUM,precision=TOL,cap=MAXIMUM,
          dependencies=[sha(Path(m.__file__))for m in (former,first,writers,source,replay)])


def note(s):return RESERVATIONS/s/'complete.json'


@lru_cache(2)
def execute(s):
    menus();cfg=spec(s);f=note(s);tic=monotonic()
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
                 QUERY,TARGET,ONLY)],flush=True)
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

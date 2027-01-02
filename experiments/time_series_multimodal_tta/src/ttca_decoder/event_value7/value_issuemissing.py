"""Do not confuse a missing publication with a returned one where a searched term was not found."""
from value_issueread import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,SETUP,
    ArgumentParser,digest,lru_cache,Counter,defaultdict,ROOT,BANK,TRACES,EARLY,TRAIN,CLOSE,MODES,FRESH,
    tag,inbox,match,title,spans,ref,FIRST_ID,eligible,combine,prior,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS,TOP,PREMIUM,probe,seen,
    AUTO,QUERY,TARGET,FULL,WILD,DIRECTION,LEARNED,TYPES,menus,training_data,ledger,estimate,
    all_receipts,read_all,PREPARED,MENU,value,weights,bids,reserve_force,unique_int)
import value_issueread,value_issuemenu,value_issuenext,value_issuelexicon,value_topicprobe,value_assimilate

BOOK=ROOT/'availability'
FILES=BANK/'availability'
REPORT=BOOK/'complete.json'


def measurement(d):
    x=d['signal'].copy()
    ok=d['receipt']>=0
    assert np.all(ok==(d['volume']>0))
    assert not np.any(~ok&(d['count']>0))
    assert np.all(np.isfinite(x)==(d['count']>0))
    x[ok&(d['count']==0)]=0.
    return x


def replay(z,program,data,kind):
    logs=[]
    for before,j in batches(z):
        if z['phase'][j[0]]==0:continue
        a,b=subset_(z,before),subset_(z,j)
        at=int(a['end'].max());assert at<b['times'].min()
        shift,hit=estimate(a,b,data[before],data[j],program,kind)
        assert not np.any(~np.isfinite(data[j])&hit)
        logs.append(pay(b,shift)|dict(shift=shift,hit=hit,through=np.full(len(j),at),ids=b['ids'],index=j))
    h={k:np.concatenate([x[k]for x in logs])for k in logs[0]}
    i=h['index'];y=subset_(z,i)
    assert (h['through']<y['times']).all()
    d=accepted(y,h)
    return dict(gain=d['gain'],delta=d['delta'],active=d['active'],found=h['hit'],changed=d['changed'],
         scale=amounts(h),cal=h['p'],end=y['end'],through=h['through'])


def refresh(t):
    z=combine(t);d=training_data(t)
    m=menus()[t];x=measurement(d);changed=np.any(np.isfinite(x)&~np.isfinite(d['signal']),axis=0)
    assert m['end']<z['times'][z['phase']==1].min()
    past=ledger(t)
    out=past.copy()
    if changed.any():
        prog=[r for i,r in enumerate(m['form'])if changed[i]]
        u=replay(z,prog,x[:,changed],DIRECTION)
        for key,v in u.items():
            if key in ('through','cal','end'):np.testing.assert_equal(past[key],v)
            else:
                out[key]=past[key].copy()
                if key=='scale':out[key][changed]=v
                else:out[key][:,changed]=v
    return out|dict(signal=x,recomputed=changed)


def qualify(h):
    return (h['active'].sum(0)>=ENOUGH)&(h['gain'].sum(0)>PREMIUM)&(h['delta'].sum(0)>=-TOL)


def diagnostic(t,g):
    y=training_data(t);z=combine(t);past=ledger(t)
    ix=z['phase']==1
    for k,cols in menus()[t]['options'].items():
        valid=(y['receipt'][ix][:,cols]>=0);present=(y['count'][ix][:,cols]>0)
        yield dict(task=t,arm=k,unique=len(cols),dates=int(ix.sum()),requests=valid.size,
            returned=int(valid.sum()),absent=int((valid&~present).sum()),positive=int(present.sum()),
            formerly=int(qualify(past)[cols].sum()),now=int(qualify(g)[cols].sum()),
            now_only=int((qualify(g)&~qualify(past))[cols].sum()),
            prior_only=int((qualify(past)&~qualify(g))[cols].sum()),
            unchanged=int((~g['recomputed'][cols]).sum()),active=int(g['active'][:,cols].sum()),
            term_missing=int((g['active'][:,cols]&~present).sum()),
            no_word_gain=float((g['gain'][:,cols]*~present).sum()),
            with_word_gain=float((g['gain'][:,cols]*present).sum()))


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),menu=sha(MENU),previous=sha(PREPARED),
        train=TRAIN,model=DIRECTION,minimum=ENOUGH,premium=PREMIUM,modules=[sha(Path(m.__file__))for m in
            (value_issueread,value_issuemenu,value_assimilate,value_topicprobe)])


@lru_cache(1)
def calculate():
    tic=monotonic();cfg=spec()
    if not REPORT.exists():
        FILES.mkdir(mode=0o700,parents=True,exist_ok=True)
        assert not (ROOT.parent/'frozen.json').exists()
        res=[];traces={}
        for t in menus():
            f=BOOK/(t+'.json');p=FILES/(t+'.npz')
            if not f.exists():
                h=refresh(t);rows=list(diagnostic(t,h));value_={'rows':rows,'cfg':cfg}
                value_['reuse']=int((~h['recomputed']).sum())
                value_['changed']=int(h['recomputed'].sum())
                value_issueread.write_file(p,h)
                publish(f,value_|dict(sha=sha(p)))
            r=read(f)
            assert r['cfg']==cfg and sha(p)==r['sha']
            traces[t]=sha(f);res+=r['rows']
            print(utc(),t,r['reuse'],r['changed'],[(x['arm'],x['formerly'],x['now'])for x in r['rows']
                          if x['arm']in(BOTH,WILD,AUTO,FULL)],flush=True)
        publish(REPORT,dict(cfg=cfg,files=traces,table=table(REPORT.with_suffix('.csv'),res),
                seconds=monotonic()-tic,utc=utc()))
    b=read(REPORT)
    assert cfg==b['cfg']and b['table']==sha(REPORT.with_suffix('.csv'))
    return b


@lru_cache(6)
def updated(t):
    f=BOOK/(t+'.json');p=FILES/(t+'.npz')
    assert sha(f)==calculate()['files'][t]and sha(p)==read(f)['sha']
    with np.load(p,allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),calculate()['seconds'])

"""Incremental ordered training. Missing text is distinct from zero occurrences within a receipt."""
from value_recurask import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,SETUP,
    ArgumentParser,digest,lru_cache,Counter,defaultdict,ROOT,BANK,TRACES,EARLY,TRAIN,CLOSE,MODES,FRESH,
    tag,inbox,match,title,spans,ref,FIRST_ID,eligible,combine,prior,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS,TOP,PREMIUM,probe,seen,
    AUTO,QUERY,TARGET,FULL,WILD,DIRECTION,LEARNED,TYPES,estimate,all_receipts,read_all,value,weights,
    bids,reserve_force,unique_int,measurement,replay,qualify,updated,WILD_NONE,index_,optimize,cue,
    SPANS,EVERY,EVERYTHING,PLAIN,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,ADAPTED,
    STAT,SCHEME,PAID,SPEC,plan,learn,LESSONS,AUTHORED,ROOM,DIR,outputs,headings)
from value_issuelexicon import WORD_LIMIT
from value_data import OUT
from value_issueread import write_file
import value_recurask,value_issueread,value_issuemenu,value_issuemissing,value_issuelexicon
from value_recurmenu import MENU,STOCK,METHOD,SLOTS,INCLUSIVE,menus
import value_recurmenu

PATH=STOCK/'past'
ASSETS=DIR/'past'
PREPARED=PATH/'history.json'
COMMON=('cal','end','through')


def fill(g,ext,changed):
    for k,v in ext.items():
        if k in COMMON:np.testing.assert_equal(g[k],v)
        elif k=='scale':g[k][changed]=v
        else:g[k][:,changed]=v
    return g


def join(g,ext):
    assert set(g)==set(ext)
    out={}
    for k,v in g.items():
        if k in COMMON:
            np.testing.assert_equal(v,ext[k]);out[k]=v
        else:out[k]=np.concatenate([v,ext[k]],axis=0 if k=='scale'else 1)
    return out


def extra(t,z,new):
    both=[read_all(t,k,new)for k in (EARLY,TRAIN)]
    all_ix=np.concatenate([d['ix']for d in both])
    pos=all_ix.searchsorted(z['ix'])
    np.testing.assert_equal(all_ix[pos],z['ix'])
    assert np.all(np.concatenate([d['when']for d in both])[pos]<z['times'][:,None])
    return np.concatenate([measurement(d)for d in both])[pos]


def supplement(t):
    z=combine(t);book=menus()[t];forms=book['form'];start=book['offset']
    assert book['end']<z['times'][z['phase']==1].min()
    past=updated(t)
    history=past['signal'];change=past['recomputed']
    assert history.shape==(len(z['ix']),start)
    after=forms[start:]
    new=extra(t,z,after)if after else np.empty((len(z['ix']),0))
    d=dict(ix=z['ix'],signal=np.column_stack([history,new]))
    for mode in TYPES:
        if mode==DIRECTION:
            g={k:v for k,v in past.items()if k not in ('recomputed','signal')}
        else:
            g={k:v.copy()for k,v in value_issueread.ledger(t,mode).items()}
            if change.any():
                p=[r for j,r in enumerate(forms[:start])if change[j]]
                fill(g,replay(z,p,history[:,change],mode),change)
        if after:g=join(g,replay(z,after,new,mode))
        np.testing.assert_equal(g['end'],z['end'][z['phase']==1])
        assert g['end'].max()<prior(t,CLOSE)['times'].min()
        assert g['gain'].shape==(len(g['end']),len(forms))
        d.update({mode+'_'+k:v for k,v in g.items()})
    return d


def spec():
    return dict(code=sha(Path(__file__)),program=sha(MENU),model=list(TYPES),seed=SEED,seeds=list(SEEDS),
          max_shift=MAXIMUM,minimum=ENOUGH,ridge=RIDGE,old=sha(value_issuemissing.REPORT),
          inputs=[sha(tag(s))for s in (EARLY,TRAIN)],dependencies=[sha(Path(m.__file__))for m in
             (value_issuemenu,value_recurmenu,value_issueread,value_issuemissing)])


def datafile(t):return ASSETS/(t+'.npz')


@lru_cache(1)
def build():
    tic=monotonic();cfg=spec()
    if not PREPARED.exists():
        assert not (OUT/'frozen.json').exists()
        ASSETS.mkdir(mode=0o700,parents=True,exist_ok=True)
        results=[];files={}
        for t,g in menus().items():
            info=PATH/(t+'.json');p=datafile(t)
            if not info.exists():
                data_=supplement(t);values=data_['signal']
                logs=[]
                for kind in TYPES:
                    h={k[len(kind)+1:]:v for k,v in data_.items()if k.startswith(kind+'_')}
                    positive=(h['gain'].sum(0)>PREMIUM)&(h['active'].sum(0)>=ENOUGH)&(h['delta'].sum(0)>=-TOL)
                    for name,opts in g['options'].items():
                        logs.append(dict(task=t,reader=kind,arm=name,unique=len(opts),
                            seen=int(np.isfinite(values[:,opts]).any(1).sum()),qualified=int(positive[opts].sum())))
                write_file(p,data_)
                publish(info,dict(cfg=cfg,file=sha(p),rows=logs))
            d=read(info);assert d['cfg']==cfg and d['file']==sha(p)
            files[t]=sha(info);results.extend(d['rows'])
            print(utc(),t,[(r['arm'],r['qualified'])for r in d['rows']if r['reader']==DIRECTION
                 and r['arm']in (BOTH,FULL,AUTO,WILD)],round(monotonic()-tic,2),flush=True)
        publish(PREPARED,dict(cfg=cfg,files=files,table=table(PREPARED.with_suffix('.csv'),results),
                seconds=monotonic()-tic,utc=utc()))
    a=read(PREPARED)
    assert a['cfg']==cfg and a['table']==sha(PREPARED.with_suffix('.csv'))
    return a


@lru_cache(6)
def training_data(t):
    f=PATH/(t+'.json')
    assert sha(f)==build()['files'][t]and read(f)['file']==sha(datafile(t))
    with np.load(datafile(t),allow_pickle=False)as d:g=dict(d)
    np.testing.assert_equal(g['ix'],combine(t)['ix'])
    return g


def ledger(t,kind=DIRECTION):
    pre=kind+'_'
    return {k[len(pre):]:v for k,v in training_data(t).items()if k.startswith(pre)}


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),build()['seconds'])

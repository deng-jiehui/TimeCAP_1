"""Fit rights to skip an order and decline its receipt. Learn prices after both proposal rounds."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_queryscope import (amounts,bids,PREMIUM,PRIMARY,PRIOR,ALWAYS,REDACT,mark,freeze,
       result,pick,review_calibration,evaluate)
from value_replyorder import evaluate_actions
from value_countertest import probe,seen,TOP
from value_trials import absent,strict
import value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook
import value_countertest,value_trials,value_localized,value_peerfeeds,value_purchases

HERE=BANK/'payoffs'
STORE=VALUES/'payoffs'
USABLE=(TWO,UNIFORM,ONLY,CONTRAST)


def fit_path(t,s):
    k=key(t,s,0)
    return HERE/(k+'.json'),STORE/(k+'.npz')


def replay(z,v,mode):
    use=select(z,v['index'])
    x=v[mode+'_delta']
    raw=pay(use,x)
    for k in ('brier','active','net'):
        np.testing.assert_equal(raw[k],v[mode+'_'+k])
    h=dict(**raw,shift=x,hit=v['n']>0)
    assert not np.any(h['active']&~h['hit'])
    outputs=[];pos=np.flatnonzero(v['step']==THIRD)
    for stamp in np.unique(v['through'][pos]):
        j=pos[v['through'][pos]==stamp]
        h0=use['end']<use['times'][j[0]]
        assert (h0==(use['end']<=stamp)).all()and not np.any(h0[j])
        a=amounts({k:q[h0]for k,q in h.items()})
        w=evaluate_actions(select(use,j),{k:q[j]for k,q in h.items()},a)
        outputs.append(w|dict(pos=j,through=np.full(len(j),max(use['end'][h0]))))
    out={k:np.concatenate([w[k]for w in outputs])for k in outputs[0]}
    np.testing.assert_equal(out['pos'],pos)
    assert np.all(out['through']<use['times'][pos])
    return dict(**out,cal=h['p'][pos],fitted=amounts(h),raw_gain=h['brier'][pos],
                raw_net=h['net'][pos],signal=h['active'][pos],index=v['index'][pos],
                n=v['n'][pos],end=use['end'][pos],times=use['times'][pos],ids=use['ids'][pos])


def declaration(t,s):
    return dict(task=t,service=s,seed=SEED,seeds=list(SEEDS),memory=sha(path(t,s)[0]),
         modes=list(USABLE),decision=THIRD,minimum=ENOUGH,cap=MAXIMUM,premium=PREMIUM,
         source=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in (value_localized,
           value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook,value_purchases)])


@lru_cache(12)
def library(t,s):
    f,p=fit_path(t,s)
    a=read(f);assert a['cfg']==declaration(t,s)
    if not a['count']:
        assert not a['file']
        return {}
    assert a['file']==sha(p)and a['table']==sha(f.with_suffix('.csv'))
    with np.load(p,allow_pickle=False)as h:
        return {mode:{k:h[mode+'_'+k]for k in a['keys']}for mode in USABLE}


def quotes(h,p,forced=False):
    v=dict(gain=h['raw_gain']if forced else h['gain'],delta=h['raw_net']if forced else h['delta'],
           active=h['signal']if forced else h['active'],cal=h['cal'])
    return bids(v,p)


def fit(t,s):
    f,p=fit_path(t,s);cfg=declaration(t,s)
    tic=monotonic()
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        d,v=memory(t,s);rows=[];h={};file=report=''
        if d['terms']:
            z=combine(t);result_={}
            for mode in USABLE:
                h=replay(z,v,mode)
                assert h['end'].max()<prior(t,CLOSE)['times'].min()
                result_.update({mode+'_'+k:q for k,q in h.items()})
                for r in d['terms']:
                    j=r['id']
                    rows.append(dict(task=t,service=s,reader=mode,id=j,n=len(h['times']),
                               support=int(h['seen'][:,j].sum()),changed=int(h['changed'][:,j].sum()),
                               raw=int(h['signal'][:,j].sum()),accepted=int(h['active'][:,j].sum()),
                               down=float(h['fitted'][j,0]),up=float(h['fitted'][j,1]),
                               savings=float(h['gain'][:,j].sum()),net=float(h['delta'][:,j].sum())))
            write_file(p,result_)
            file=sha(p);report=table(f.with_suffix('.csv'),rows)
        publish(f,dict(cfg=cfg,file=file,table=report,count=len(d['terms']),keys=list(h),
             seconds=monotonic()-tic,utc=utc()))
    a=library(t,s)
    print(utc(),t,s,read(f)['count'],[(k,len(h['times']))for k,h in a.items()],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('service',choices=[POINT,AREA,SECTORS,REPORTS])
    s=p.parse_args().service
    for t in TASKS:
        if s in sources(t):fit(t,s)

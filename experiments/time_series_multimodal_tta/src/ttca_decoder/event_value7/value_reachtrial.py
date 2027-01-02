"""Recover historical scores only for billed reports. Repeat the fee match on every target."""
from value_reachcost import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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
from value_reach import SCOPE,CACHE,PLANS,prepare_history,memory,avg,features,association,score
from value_crossproposal import intro,TOPICS as OLD,interpreted
from value_funnelask import descriptions,group
from value_crossproposal import code,cleanse
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_reach,value_funnelask,value_crossconfirm
from value_reachask import TOPICS,TAG,topics,statements,vectors
from value_topicprobe import gradients
from value_actionloss import infer
import value_reachask,value_topicprobe,value_actionloss
from value_reachcontrast import PROFILE,EPS,projection,out,numerical,prices,catalog
from value_crosssearch import DEPTH
import value_reachcontrast
from value_reachwrite import GEN,CATALOG,KEY,ready
from value_issuemenu import (AUTO,TARGET,FULL,EVERY,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,CONTROL,LEVEL_A)
from value_issueread import DIRECTION,LEARNED,TYPES
from value_issuecost import (DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
        PLAIN_READ,NO_PAY,exact)
import value_reachwrite,value_issuemenu,value_issueread,value_issuecost
from value_reachmenu import (STOCK,MENU,SLOTS,ADAPTED,TRIAL,QUERY,WILD,TOPIC_ONLY,FIRST_FOUND,
    GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,menus)
from value_issueread import vector
import value_reachmenu
from value_reachread import (PREPARED,training_data,ledger,time_table,read_reports,solve)
import value_reachread,value_topicvalue,value_singletest,value_crossoptions,value_countertest,value_trials
from value_reachcost import (FOLDER,INDEPENDENT,ASSIGN,REPLAY,ARMS,primary,further,method,price,MISSED,
          note,orders,paid,fixed as booked,union,PREVIOUS)
import value_reachcost

RUN=STOCK/'responses'


def news(t,z,d,s):
    if t not in eligible():
        n=np.empty((len(z['ix']),0),int);m=n.astype(bool)
        u=dict(x=np.empty((*n.shape,z['p'].shape[-1])),seen=m,bill=n,known=n,latest=n,ready=m,
            receipt=n,support=n,a=np.empty((0,2)))
        return {k:u for k in (*TYPES,MISSED)},0
    program=menus()[t]['form'];take=union(d,len(program))
    info=read_reports(t,z,program,take)
    a=combine(t);train=training_data(t)['signal']
    assert a['end'].max()<z['times'].min()
    shown=take&info['seen']
    tab=dict(seen=shown,bill=info['bill'],known=shown.astype(int),
       receipt=np.where(take,info['source'][None],-1),support=info['support'],
       latest=np.where(shown,np.maximum(a['end'].max(),info['latest']),0))
    assert (tab['latest']<z['times'][:,None]).all()
    primary_=np.zeros_like(take)
    order=d[BOTH];j=np.flatnonzero(order>=0);primary_[j,order[j]]=True
    alternate=read_reports(t,z,program,primary_,MISPAIRED)
    for k in ('bill','known','latest'):np.testing.assert_equal(info[k],alternate[k])
    out={}
    for kind in (*TYPES,MISSED):
        signal=alternate['signal']if kind==MISSED else info['signal']
        mode=LEARNED if kind==LEARNED else DIRECTION
        x=np.zeros((*shown.shape,z['p'].shape[-1]))
        valid=np.zeros_like(shown)
        use=np.isfinite(signal).any(0)
        if use.any():
            sub=[op for op,j in zip(program,use)if j]
            x[:,use],valid[:,use]=solve(t,a,z,sub,train[:,use],signal[:,use],mode)
        assert not np.any(valid&~shown)and not np.any(x[~valid])
        out[kind]=tab|dict(x=x,ready=valid,a=ledger(t,mode)['scale'])
    return out,info['purchases']


def serve(t,z,d,g,arm):
    key=method(arm)
    q=d[key];mode=arm if arm in (REDACT,ALWAYS)else ALWAYS if arm==NO_PAY else BOTH
    clip=None
    if arm in (CAP,CAP_AUTO):
        clip=seen(d[BOTH],g,'seen')&seen(d[DAY_AUTO],g,'seen')
    v,c,h=probe(z,q,g,g['a'],TOP,mode,limit=clip)
    strict(z,v)
    src=np.where(q>=0,seen(q,g,'receipt'),-1)
    size=seen(q,g,'support');got=h['hits']>0
    assert not np.any((~got|~h['seen'])&h['modified'])
    assert np.all(h['latest']<z['times'])
    h.update(receipt=src,support=size,same_cost_available=d['matched'])
    c.update(task=t,arm=arm,words=0,witness_estimates=int(size.sum()),distinct=len(np.unique(src[got])),
       substitution=int(d['matched'].sum())if arm==FIX else 0,raw_shown=0 if mode==REDACT else int(h['seen'].sum()))
    return v,c,h


def setting(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),method=TRIAL,stage=s,
            menu=sha(MENU),archive=sha(PLANS),requests=sha(note(s)),hypotheses=primary(),
            secondary=further(),arms=list(ARMS),previous=sha(PREPARED),
            old=sha(mark(value_crossoptions.TRIAL,s))if s==CLOSE else '',
            modules=[sha(Path(m.__file__))for m in
            (value_reachcost,value_reachread,value_crossforecast,value_countertest,value_trials)])


def suite(t,s):
    z=prior(t,s);d=booked(t,s);scores=starting(t,s)
    assert set(scores).isdisjoint(ARMS)
    if s==CLOSE:
        previous=result(value_crossoptions.TRIAL,t,s)
        np.testing.assert_equal(previous["ids"],z["ids"])
        scores[PREVIOUS]=pick(previous,value_crossoptions.FULL)
    g,purchases=news(t,z,d,s);rows=[];traces={}
    for k in ARMS:
        kind=MISSED if k==MISSED else LEARNED if k in (SIMPLE,FREE,LEARNED_DAY,PLAIN_READ)else DIRECTION
        v,c,h=serve(t,z,d,g[kind],k)
        scores[k]=v;rows.append(c);traces[k]=h
    for name in ('pred','p'):np.testing.assert_equal(scores[REDACT][name],z[name])
    for k in (FIX,REDACT,ALWAYS,PLAIN_READ,WRONG,FIRST,PERMUTE,FIXED,MISSED):
        for label in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    for k in (FIXED,PERMUTE,WRONG,FIRST,CONTROL):
        mask=d[k]>=0
        np.testing.assert_equal(traces[k]['receipt'][mask],traces[BOTH]['receipt'][mask])
    np.testing.assert_equal(traces[CAP]['seen'],traces[CAP_AUTO]['seen'])
    for k in (CAP,CAP_AUTO,DAY_AUTO,LEARNED_DAY):
        np.testing.assert_equal(traces[k]['untaken'],traces[BOTH]['untaken'])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,purchases=purchases,file=sha(p)))
    v=read(f)
    assert v['cfg']==setting(s)and v['file']==sha(p)and rows==v['rows']
    return scores


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    tic=monotonic();orders(s);cfg=setting(s)
    freeze(TRIAL,s,cfg,suite,False)
    f=RUN/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path=f.parent/(t+'.json');m=read(path)
        assert m['cfg']==cfg and m['file']==sha(path.with_suffix('.npz'))
        files[t]=sha(path);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and files==v['files']and sha(mark(TRIAL,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)

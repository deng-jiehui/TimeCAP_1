"""One fresh article per decision, recording paid requests, actual text matched, and abstention."""
from value_appendices import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_appendices import split,terms,records,INVENTORY
from value_appendices import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_appendices import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_appendices import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask
from value_appendices import (ROOT,BANK,TRACK,ASSET,TYPE,DESCRIPTOR,FIRST_ID,sections,passage,spans,ref,
    title,end,visible,index)
import value_appendices
from value_pairedask import TOPICS as OLD,saved
from value_crossproposal import TOPICS as FIRST_TOPIC,interpreted
import value_crossproposal
from value_issuequery import (LOG,BOARD,BEFORE,ADDED,DELAYED,VERSION,split_by_issue,view,
    head_scores,choose,open_sections,take,issue_lookup)
from value_data import data,SETUP
import value_issuequery
from value_issuefiles import (FRESH,OLD_NEWS,WAIT,MODES,words,match,tag,loc,INBOX,PRIVATE,re)
import value_issuefiles
from value_issuenext import eligible_days,inbox,assemble
from value_topiccredit import split_times,evidence,MIN
from value_actionloss import control,infer
from value_singletest import (batches,subset_,possible,pay,amounts,accepted,MAXIMUM,
     RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,
     metadata,review_calibration,evaluate,reserve,result,pick)
from value_passagerevise import (BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS)
from value_crossproposal import display
import value_issuenext,value_topiccredit,value_actionloss,value_assimilate,value_singletest
from value_issuelexicon import (HISTORY,TRACES,HEADS,CUES,HINTS,STAR,WORD_LIMIT,clause,keys,parse,positions,
    headlines,retrieve,sparse,corpus,periods,stable,vocabulary,inspect,detail,grade,inventory,learn)
import value_issuelexicon
from value_issueask import (PLAN as PREVIEW,QUESTIONS as EARLIER,ANSWERS as FIRST_ANSWERS,
    STAT,EXTRA,SCHEME,TOP_REQUEST,CUE_REQUEST,brief,parents,ratings,cues as original,rank,
    questions as proposed,answers as preliminary,topic as original_header)
import value_issueask
from value_issueground import (PLAN,QUESTIONS,ANSWERS,BROAD,broad,questions,answers)
from value_topicprobe import gradients,orientation
from value_assimilate import normal
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,unique_int)
import value_topicprobe,value_issueground,value_countertest,value_soloarchive
from value_issuemenu import (METHOD,STOCK,MENU,AUTO,QUERY,TARGET,FULL,FULL_SAME,EVERY,EVERYTHING,PLAIN,
     WILD,WILD_NONE,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,REVERSE,NO_TRAIN,SLOTS,
     ADAPTED,SPANS,cue,optimize,index_,menus)
import value_issuemenu
from value_issueread import (PATH,ASSETS,PREPARED,DIRECTION,LEARNED,TYPES,all_receipts,counts,score,read_all,
     train_rows,vector,direction,estimate,datafile,play,training_data,replay,ledger,bids)
import value_issueread,value_crossoptions,value_topicvalue
from value_issuecost import (TRIAL,FOLDER,DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,
     CAP,CAP_AUTO,PLAIN_READ,NO_PAY,INDEPENDENT,ASSIGN,REPLAY,ARMS,primary,further,method,price,
     assign,note,orders,paid,exact,fixed as booked,union)
import value_issuecost,value_trials

RUN=STOCK/'responses'
EVIDENCE=BANK/'return'


def query_cost(program,queries):
    n=np.array([len(x['terms'])for x in program],int)
    c=np.zeros(len(queries),int)
    ok=queries>=0;c[ok]=n[queries[ok]]
    return c


def return_file(t,s):return EVIDENCE/s/(t+'.npz')


def orders_read(t,s,d):
    f=RUN/s/(t+'_text.json');p=return_file(t,s)
    m=menus()[t]['form'];take=union(d,len(m))
    cfg=dict(code=sha(Path(__file__)),program=sha(MENU),order=sha(note(s)),
             inbox=sha(tag(s)),access=digest(take.astype(int).tolist()),reader=sha(Path(value_issueread.__file__)))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        q=read_all(t,s,m,allow=take)
        p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_file(p,q)
        publish(f,dict(cfg=cfg,sha=sha(p),n=int(take.sum()),distinct=len(np.unique(q['receipt'][q['receipt']>=0]))))
    v=read(f);assert v['cfg']==cfg and v['sha']==sha(p)
    with np.load(p,allow_pickle=False)as x:g=dict(x)
    np.testing.assert_equal(g['taken'],take)
    return g


def news(t,z,d,s):
    if t not in eligible():
        n=np.empty((len(z['ix']),0),int);m=n.astype(bool)
        u=dict(x=np.empty((*n.shape,z['p'].shape[-1])),seen=m,bill=n,known=n,latest=n,ready=m,
            receipt=n,count=n,a=np.empty((0,2)))
        return {k:u for k in TYPES},[]
    program=menus()[t]['form']
    r=orders_read(t,s,d)
    np.testing.assert_equal(z['ix'],r['ix'])
    a=combine(t)
    train=training_data(t)
    assert a['end'].max()<z['times'].min()
    visible=r['receipt']>=0
    inputs=dict(seen=visible,bill=r['volume'],known=visible.astype(int),receipt=r['receipt'],
            count=r['count'],latest=np.where(visible,np.maximum(r['when'],a['end'].max()),0))
    assert (inputs['latest']<z['times'][:,None]).all()
    updates={}
    for method_ in TYPES:
        x,valid=estimate(a,z,train['signal'],r['signal'],program,method_)
        assert np.all(~valid|visible)and not np.any((r['count']==0)&valid)
        updates[method_]=inputs|dict(x=x,ready=valid,a=ledger(t,method_)['scale'])
    return updates,program


def serve(t,z,d,g,arm,program):
    method_=method(arm)
    q=d[method_];mode=arm if arm in (REDACT,ALWAYS)else ALWAYS if arm==NO_PAY else BOTH
    clip=None
    if arm in (CAP,CAP_AUTO):
        clip=seen(d[BOTH],g,'seen')&seen(d[DAY_AUTO],g,'seen')
    v,c,h=probe(z,q,g,g['a'],TOP,mode,limit=clip)
    strict(z,v)
    doc=np.where(q>=0,seen(q,g,'receipt'),-1)
    counts=seen(q,g,'count')
    opened=(doc>=0)
    h.update(receipt=doc,mentions=counts,keywords=query_cost(program,q),same_cost_available=d['matched'])
    assert np.all(opened==(h['hits']>0))and np.all((counts>0)|~h['modified'])
    assert np.all(h['latest']<z['times'])
    c.update(task=t,arm=arm,words=int(h['keywords'].sum()),support=int(np.sum(counts>0)),
            usable=int(np.sum((counts>0)&h['seen'])),minutes=int((doc>=FIRST_ID).sum()),
            distinct=len(np.unique(doc[opened])),substitution=int(d['matched'].sum())if arm==FIX else 0,
            raw_shown=0 if mode==REDACT else int(h['seen'].sum()))
    return v,c,h


def setting(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),method=TRIAL,stage=s,
            menu=sha(MENU),archive=sha(tag(s)),requests=sha(note(s)),hypotheses=primary(),
            secondary=further(),arms=list(ARMS),previous=sha(PREPARED),modules=[sha(Path(m.__file__))for m in
            (value_issuecost,value_issueread,value_countertest,value_trials)])


def suite(t,s):
    z=prior(t,s);d=booked(t,s);scores=starting(t,s)
    assert set(scores).isdisjoint(ARMS)
    g,program=news(t,z,d,s);rows=[];traces={}
    for k in ARMS:
        kind=LEARNED if k in (SIMPLE,FREE,LEARNED_DAY,PLAIN_READ)else DIRECTION
        v,c,h=serve(t,z,d,g[kind],k,program)
        scores[k]=v;rows.append(c);traces[k]=h
    for name in ('pred','p'):np.testing.assert_equal(scores[REDACT][name],z[name])
    for k in (FIX,REDACT,ALWAYS,PLAIN_READ,WRONG,FIRST):
        for label in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    for k in (FIXED,POSITIVE,WRONG,FIRST,LEVEL_A):
        mask=d[k]>=0
        np.testing.assert_equal(traces[k]['receipt'][mask],traces[BOTH]['receipt'][mask])
    np.testing.assert_equal(traces[CAP]['seen'],traces[CAP_AUTO]['seen'])
    for k in (CAP,CAP_AUTO,DAY_AUTO,LEARNED_DAY):
        np.testing.assert_equal(traces[k]['untaken'],traces[BOTH]['untaken'])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,raw=sha(return_file(t,s))if t in eligible()else '',file=sha(p)))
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
        if t in eligible():assert m['raw']==sha(return_file(t,s))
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

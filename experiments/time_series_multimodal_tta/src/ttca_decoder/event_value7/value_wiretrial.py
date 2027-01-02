"""Joint evaluation of what to ask, how to follow up, and whether to use the reply."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

from value_wirelearn import (LEDGER,learn,memory,first_left,screen,name,groups,auto)
import value_wirelearn,value_crossproposal

from value_wireask import (TOPICS,FOLLOW,STEP,topics,vectors,find,texts)
import value_wireask

from value_wiremenu import (TRIAL,MENU,AUTO,TARGET,QUERY,WIDE,SINGLE,FIRST_ONLY,EARLIER,PEER,CPI,
             REPLACE,EACH,LEARNED,menus)
import value_wiremenu,value_topicvalue

from value_wireread import PREPARED,ledger,replay,adjust
import value_wireread

from value_wirebuy import (note,order,requested,FIRST_ARMS,FORCED,UNFILTERED)
from value_countertest import deliver
import value_wirebuy,value_countertest

from value_wireaccess import (FULL,ONCE,FIX,DAY_AUTO,IDENT,SAFE,ABSENT,LAGGED,DELAY,DELTA,CONTROL,ARMS,
            requests,singles,load,read_orders,ordered)
import value_wireaccess,value_trials

RUN=BASE/'answers'
LEGACY='previous_automatic'
MIX='previous_joint'
INDEPENDENT='previous_budget'
VERSIONS=(BOTH,LAGGED,DELAY,ABSENT)


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,WIDE,SINGLE,FIX,DAY_AUTO,SAFE,IDENT,AUTO,QUERY,TARGET,NO_TOPIC,
                NO_WORD,NEITHER,EARLIER,ONCE,REDACT,LEGACY,MIX,INDEPENDENT]),
           QUERY+','+AUTO,TARGET+','+AUTO,WIDE+','+PEER+','+SINGLE]


def further():
    return [','.join([BOTH,SHUFFLED,FLIPPED,FORCED,UNFILTERED,FULL,ALWAYS,ABSENT,LAGGED,DELAY,
                         CPI,REPLACE,FIRST_ONLY,EACH]),
        ','.join([ONCE,FIRST_ONLY,PRIMARY,SINGLE,DAY_AUTO]),','.join([FULL,WIDE,FIX,ONCE]),
        AUTO+','+WIDE,PEER+','+EARLIER]


def section(arm):return arm if arm in VERSIONS else BOTH


def requirement(q,link):
    return [j for v in q for j in (v,singles(v,link))]


def respond(z,q,arm,proof,model,d,scale,answers):
    x,ok,_=answers;link=np.array(model['single'],int)
    r=np.arange(len(q));asked=q>=0
    j=singles(q,link)
    pair=(q!=j)&asked
    use_first=pair&~ok[r,q]
    choice=np.where(use_first,j,q)
    raw=np.where(asked[:,None],x[r,choice],0.)
    found=ok[r,choice]&asked
    if arm==SAFE:
        # A compulsory purchase need not compel adoption under the free automatic policy.
        raw[d['primary'][r,choice]<=0.]=0.
    if arm==REDACT:raw.fill(0.)
    assert not np.any(raw[~found])
    coef=np.ones_like(scale)if arm==ALWAYS else scale
    out,gate=deliver(z,choice,raw,found,coef,TOP)
    out['request'][:]=q
    out['observed'][:]=proof['seen'].any(1)
    strict(z,out)
    changed=(out['step']>0).any(0);flip=(out['pred']!=z['pred']).any(0)
    assert not np.any(changed&~found)and not np.any(flip&~changed)
    trace={k:v for k,v in proof.items()if k!='x'}
    got=proof['seen'].any(1)
    flat=got&~found
    zero=found&~gate['active']
    declined=found&gate['active']&~changed
    parts=[~asked,asked&~got,flat,zero,declined,changed]
    assert np.all(np.stack(parts).sum(0)==1)
    return out,trace|dict(arm_index=q,choice=choice,stopped=~asked,failed=asked&~got,flat=flat,
        zero=zero,declined=declined,modified=changed,flipped=flip,single_return=use_first,
        reply=found,raw_step=raw,retention=gate['w'],direction=gate['sign'])


def count(t,arm,h,matched):
    paid=h['paid'];seen=h['seen']
    prices=paid&h['prices']
    row=dict(task=t,arm=arm,n=len(paid),initial=int(paid[:,0].sum()),follow=int(paid[:,1].sum()),
             paid=int(paid.sum()),returned=int(seen.sum()),missing=int((paid&~seen).sum()),
             underlying=int(h['bill'].sum()),price=int(prices.sum()),public_price=int((prices&seen).sum()),
             matched=int(matched[:,0].sum())if arm==FIX else int(matched[:,1].sum())if arm==IDENT else 0,
             viewed=int(h['active'].sum()),any_read=int(seen.any(1).sum()))
    for k in ('stopped','failed','flat','zero','declined','modified','flipped','single_return'):
        row[k]=int(h[k].sum())
    row['retained']=row['any_read']-row['modified']
    return row


def decisions(t,z,s,d,archive_,clock,context,prior_rows,program,learning):
    if program:
        q,matched,first=ordered(archive_,context,prior_rows,z,clock,d,program)
        forms=np.asarray(program['forms'],int)
        training=learning['fitted']
    else:
        # A negative control receives no queries and contributes no learning data.
        forms=np.array([[0,-1]])
        program=dict(forms=forms.tolist(),single=[0])
        q={k:np.full(len(clock),-1,int)for k in ARMS}
        d=d|dict(primary=np.zeros((len(clock),1)))
        matched=np.zeros((len(clock),2),bool);first=0;training=np.zeros((1,2))
    scores={};traces={};rows=[];cost={}
    for version in VERSIONS:
        family=[u for u in ARMS if section(u)==version]
        asks=requirement([q[u]for u in family],np.asarray(program['single'],int))
        predictions=read_orders(archive_,prior_rows,clock,z,context,program,asks,version)
        cost[version]=predictions[-1]
        for u in family:
            fields=requests(q[u],forms)
            text=load(archive_,clock,fields,REDACT if u==REDACT else version)
            item,h=respond(z,q[u],u,text,program,d,training,predictions)
            scores[u]=item
            rows.append(count(t,u,h,matched))
            traces[u]=h
    for k in (REDACT,ALWAYS,FIX,IDENT,SAFE,ABSENT,DELAY,LAGGED,DAY_AUTO):
        np.testing.assert_equal(traces[k]['paid'],traces[BOTH]['paid'])
    for k in (REDACT,ALWAYS,FIX,ABSENT):
        for label in ('seen','bill'):np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    for k in ('p','pred'):
        np.testing.assert_equal(scores[REDACT][k],z[k])
        unchanged=~traces[BOTH]['prices'].any(1)
        for u in (ABSENT,LAGGED):
            np.testing.assert_allclose(scores[BOTH][k][:,unchanged],scores[u][k][:,unchanged],atol=1.e-10,rtol=1.e-10)
    return scores,rows,traces,matched,dict(first=first,merged=cost)


def older(t,z,s):
    scores=starting(t,s)
    if s==CLOSE:
        previous=result('focus',t,s);joint=result('topicunion',t,s)
        for g in (previous,joint):np.testing.assert_equal(g['ids'],z['ids'])
        scores[LEGACY]=pick(previous,WIDE)
        scores[MIX]=pick(joint,'joint')
        scores[INDEPENDENT]=pick(joint,'budget_open')
    return scores


def setting(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),method=TRIAL,stage=s,
           first=sha(note(s)),primary=primary(),other=further(),arms=list(ARMS),through=sha(PREPARED),
           previous=[sha(mark(t,s))for t in ('focus','topicunion')]if s==CLOSE else [],
           modules=[sha(Path(m.__file__))for m in
            (value_wireaccess,value_wirebuy,value_wireread,value_countertest,value_trials)])


def suite(t,s):
    z=prior(t,s);d=requested(t,z,s);idx=indices(t,z);scores=older(t,z,s)
    if t in eligible():
        a=combine(t);h=indices(t,a);m=menus()[t];g=ledger(t)
    else:a=h=m=g=None
    values,rows,traces,matched,billing=decisions(t,z,s,d,listings(t),idx,a,h,m,g)
    assert set(scores).isdisjoint(values)
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),matched=matched,
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,purchases=billing,file=sha(p)))
    v=read(f)
    assert v['cfg']==setting(s)and v['file']==sha(p)and rows==v['rows']
    return scores|values


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    tic=monotonic();order(s);cfg=setting(s)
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

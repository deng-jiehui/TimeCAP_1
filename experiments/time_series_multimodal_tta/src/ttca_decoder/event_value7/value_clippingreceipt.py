"""Read only the frozen posting lists. A non-event, an unobserved slot and a masked hit stay distinct."""
from value_clippingtrade import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re
from value_clippingask import (ROOT,BACKEND,BASE,WORD,DRAFT,NEWS,ANGLES,SUGGEST,TERMS,header,subject,names,
    initial,cfg,run,subjects,query_jobs,prompt,drafts,options)
from value_airedwords import (PUBLISHED,TALK,RULES,CHANNELS,readback,checked,csr_matrix,LENGTH)
from value_assimilate import normal
from value_topicunion import PRIMARY,PRIOR
from value_actionloss import condition
import value_clippingask,value_airedwords,value_assimilate,value_actionloss
from value_clippingdesk import (REFERENCE,NAMES,PROVIDERS,MAX_TERMS,SLAB,SUPPORT,FREQUENT,UNIT,REGULAR,STOP,
    READY,desk,shelf,counts,measure,observed,menu,contrast,standard,summary,signals,strength,candidates,
    shortlist,expand,dictionary,normal,condition,data)
import value_clippingdesk
from value_clippingseed import (vectors,storage,vi,META,signature,query,REGISTER,DRAFT_ARM,BASIC,MATCH,
    AUTO,TRIAL,WIDTH,accept_topic,resolve,initial_rows,setup,cues,title_query)
import value_clippingseed,value_inquiry,value_incrementask
from value_clippingstudy import (PRIOR_FEEDBACK,DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,
    sliced,read_signal,semantic,rows,prior_feedback)
import value_clippingstudy
from value_clippingedit import (TOPIC,AUTHOR,STAGES_,NONE,FULL,POLICIES,SINGLE,TICKETS,policies)
from value_purchases import value
from value_countertest import probe,seen,ALWAYS,REDACT
from value_family import pairs,evaluate,BASE as COMPARE
from value_trials import freeze,review_calibration
from value_duelledger import CHUNK
import value_clippingedit,value_purchases,value_countertest,value_trials
from value_clippingtrade import (BIDS,HISTORY,DONE,DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
      WRITERS,CONTROLS,COUNCIL,OPEN,config,market,mandate,reserve,requested)
from value_clippingtrade import FRAMES,MARGINAL,EQUAL
from value_duelread import collect
import value_clippingtrade,value_duelread

BOTH_HIT='same_delivery'
AUTO_HIT='same_delivery_auto'
FULL_FORCED='always_when_proposed'
NOBROADCAST='remove_station'
NOPRESS='remove_press'
NOFORUM='remove_forum'
ONLYTV='only_station'
ONSITE='broadcast_simulation'
DELAYED='delayed_simulation'
HEAD='no_document_body'
NO_AUTO='auto_without_station'
SPLIT=(BOTH_HIT,AUTO_HIT,ALWAYS,REDACT,FULL_FORCED)
CHANNELS_=(NOBROADCAST,NOPRESS,NOFORUM,ONLYTV,HEAD,NO_AUTO)
STRATA=(ONSITE,DELAYED)
EXTRA=SPLIT+CHANNELS_+STRATA
ARMS=OPEN+EXTRA
RECEIPTS=ROOT/'receipts'


def supply(r,questions,buy,component='body'):
    m=shelf(r['kind'])
    x=np.zeros(buy.shape,int)
    if component not in m:return x
    for j,terms in enumerate(questions):
        rows=np.flatnonzero(buy[:,j]&r['visible'])
        addresses=[m['col'][w]for w in terms if w in m['col']]
        if len(rows)and len(addresses):
            col=m[component][r['rows'][rows]][:,addresses]
            x[rows,j]=col.sum(axis=1).A1
    return x


def read_counts(records,items,buy):
    p=[];values=[]
    active=buy.any(1)
    for r in records:
        x=supply(r,items,buy)
        p.append(x)
        if r['kind']==PUBLISHED:values.append(supply(r,items,buy,'title'))
        else:values.append(x)
    rows=np.stack(p,axis=2);titles=np.stack(values,axis=2)
    assert not rows[~buy].any()and not titles[~buy].any()
    def status(k):return np.column_stack([r[k]for r in records])*active[:,None]
    return dict(raw=rows,titles=titles,volume=status('size'),documents=status('documents'),at=status('at'))


def materialize(d,buy,visible,title=False):
    x=np.where(visible[None,None,:],d['titles'if title else 'raw'],0)
    size=np.where(visible[None,:],d['volume'],0)
    exposure=measure(x,size[:,None,:])
    exposure[~buy]=np.nan
    return dict(raw=x,reading=exposure,volume=size,documents=d['documents'],at=d['at'])


def grid(t,z,past,book,q,rule=REFERENCE,versions=(FULL,),stations=PROVIDERS):
    ids,buy,mapping=collect(q,len(z['times']))
    labels=book[1];m=len(ids);n=len(z['times']);k=z['p'].shape[2]
    def empty():
        a=np.zeros((n,m),int)
        return dict(seen=a>0,ready=a>0,known=a,bill=a,x=np.zeros((n,m,k)),latest=a,
                    words=a,pages=a,extent=a,station=a,report=a,posts=a,blocks=a)
    if not ids:return mapping,np.empty((0,2)),{v:empty()for v in versions}
    trusted=desk(past)
    rows=desk(z,rule,stations)
    assert len(trusted)==len(rows)
    if stations==PROVIDERS:assert [r['provider']for r in trusted]==[r['provider']for r in rows]
    requests=[labels[j]for j in ids]
    earlier=observed(trusted,requests)
    got=read_counts(rows,requests,buy)
    kinds=np.array([r['kind']for r in rows])
    press=kinds==PUBLISHED;forum=kinds==TALK;station=~(press|forum)
    hide={NOBROADCAST:station,NO_AUTO:station,NOPRESS:press,NOFORUM:forum,ONLYTV:~station}
    pad=np.zeros(len(rows),bool)
    ans={}
    for k_ in versions:
        d=materialize(got,buy,~hide.get(k_,pad),title=k_==HEAD)
        h=read_signal(past,z,earlier,d)
        assert np.all(h['stamp']<z['times'])
        assert not np.any(h['shift'][~buy])and not np.any(h['hit'][~buy])
        def ticks(vector):return buy*vector[:,None]
        def total(w):return d['raw'][:,:,w].sum(axis=2)
        ans[k_]=dict(seen=h['hit'],x=h['shift'],known=h['known'],ready=h['ready'],
          bill=ticks(got['documents'].sum(1)),latest=ticks(h['stamp']),
          words=buy*np.array([len(v)for v in requests])[None],
          pages=ticks(got['documents'][:,press].sum(1)),extent=ticks(got['volume'].sum(1)),
          station=total(station),report=total(press),posts=total(forum),blocks=ticks(got['documents'][:,station].sum(1)))
    return mapping,book[2]['coeff'][ids],ans


def decode(z,q,coef,g,original,mode,limit=None):
    item,base,trace=probe(z,q,g,coef,TOP,mode,limit)
    item['request']=np.broadcast_to(original,z['pred'].shape).copy()
    strict(z,item)
    trace['q']=original
    trace['amended']=(z['pred']!=item['pred']).sum(0)
    for k in ('words','extent','station','report','posts','blocks','pages'):
        trace[k]=seen(q,g,k);base[k]=int(trace[k].sum())
    trace['missing_source']=(q>=0)&(trace['extent']==0)
    trace['empty_result']=(q>=0)&(trace['extent']>0)&(trace['hits']==0)
    for k in ('missing_source','empty_result'):base[k]=int(trace[k].sum())
    assert base['failed']==base['missing_source']+base['empty_result']
    base['not_adopted']=int(np.sum(trace['seen']&~trace['modified']))
    return item,base,trace


def ordered_values(q,g,name):
    ix=np.flatnonzero(q>=0)
    x=g[name]
    y=np.zeros((len(q),*x.shape[2:]),x.dtype)
    y[ix]=x[ix,q[ix]]
    return y


def resolve_all(t,s,z):
    r=requested(t,s);past=train(t);book=market(t)
    for field in ('ids','times'):np.testing.assert_equal(z[field],r[field])
    original=dict(zip(OPEN,r['questions'],strict=True))
    mapping,coef,v=grid(t,z,past,book,original,versions=(FULL,))
    materials={FULL:v[FULL]}
    views={k:original[k]for k in (FULL,SAME)}
    extras,special,w=grid(t,z,past,book,views,versions=CHANNELS_+(FULL,))
    for k,j in views.items():
        for key in v[FULL]:
            np.testing.assert_allclose(ordered_values(mapping[k],v[FULL],key),ordered_values(extras[k],w[FULL],key),
                  rtol=0.,atol=1.e-12)
    simulated={k:grid(t,z,past,book,{FULL:original[FULL]},rule)
                       for k,rule in ((ONSITE,'aired'),(DELAYED,'slow'))}
    both=seen(mapping[FULL],v[FULL],'seen')&seen(mapping[SAME],v[FULL],'seen')
    items={};reports=[];details={}
    for k in ARMS:
        target=k if k in OPEN else SAME if k in (AUTO_HIT,NO_AUTO)else FORCE if k==FULL_FORCED else FULL
        regime=ALWAYS if k in (ALWAYS,FULL_FORCED)else REDACT if k==REDACT else FULL
        limit=both if k in (BOTH_HIT,AUTO_HIT)else None
        if k in CHANNELS_:q,a,g=extras[target],special,w[k]
        elif k in STRATA:
            h,a,view=simulated[k];q=h[target];g=view[FULL]
        else:q,a,g=mapping[target],coef,v[FULL]
        item,b,d=decode(z,q,a,g,original[target],regime,limit)
        items[k]=item;reports.append(b|dict(task=t,arm=k));details[k]=d
    for k in CONTROLS+(SAME,ALWAYS,REDACT,BOTH_HIT,AUTO_HIT,NOBROADCAST,NO_AUTO):
        for field in ('words','cost','pages','blocks','extent','latest'):
            np.testing.assert_equal(details[k][field],details[FULL][field])
    for group in MARGINAL.values():
        for k in group:
            for field in ('words','cost','pages','blocks','extent','latest'):
                np.testing.assert_equal(details[k][field],details[group[0]][field])
    for field in ('p','pred'):np.testing.assert_equal(items[REDACT][field],z[field])
    np.testing.assert_equal(items[BOTH_HIT]['observed'],items[AUTO_HIT]['observed'])
    return items,reports,details

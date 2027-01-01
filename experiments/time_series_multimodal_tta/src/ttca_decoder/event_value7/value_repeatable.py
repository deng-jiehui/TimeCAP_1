"""Require potential value to recur in two disjoint historical periods before spending a request."""
from value_credit import (np,Path,sha,TASKS,SEEDS,SEED,OUT,freeze,review_calibration,STAGES,ArgumentParser,
        context,posterior,strict,absent,publication,apply,targets,accumulate,similarity,post,
        STEPS,DEFAULT,recipe,EPS,POST,priors,read,phases,limit,names,select,proposal,reword)
from value_news import choose,pool,rename,same_cost,OPEN,TRAINED,FROZEN
from value_bridge import revise
from value_trials import mark
from value_data import DAY,data,training,table,publish,utc,monotonic
from value_last import source_free,BASE
from value_check import metrics
import value_credit,value_news,value_shared
from value_exchange import receipts
from value_textpool import obtain

READERS=dict(word=value_shared.scores,field=receipts)
TRIAL='recur'
TARGETS=('agent','auto','joint','free')
LEVELS=('evidence','gross','proper','blind','log','uniform','flat','shuffle','single','soft','no_clock')
FRACTION=3/5
ROOT=OUT/'diagnosis/origin_shift'


def periods(time,end,twice):
    if not twice:return (np.ones(len(time),bool),)
    clock=np.unique(time)
    boundary=clock[int(len(clock)*FRACTION)]
    past,later=end<boundary,time>=boundary
    assert not (past&later).any()
    if past.any():assert max(end[past])<min(time[later])
    return past,later


def lead(z):
    # Forecast time and target interval are public before search. No delivery information here.
    gap=(z['start']-z['times'])/DAY
    length=(z['end']-z['start'])/DAY
    assert (gap>=0).all()and (length>0).all()
    return np.column_stack([gap,np.log(length)])


def past_lead(t,z,h):
    d=data(t)
    lut={uid:i for i,uid in enumerate(d['ids'])}
    idx=np.array([lut[k]for k in h['ids']])
    np.testing.assert_array_equal(d['times'][idx],h['times'])
    assert d['end'][idx].max()<z['times'].min()
    return lead({key:d[key][idx]for key in ('times','start','end')})


def stable(w,reward,shadow,masks,discount):
    # The same dose must have helped in each period. Zero is always permitted.
    direct=[];nets=[]
    for ok in masks:
        a=accumulate(w*ok,reward)
        b=accumulate(w*ok,shadow)
        direct.append(a)
        claim=a-discount*b.max(-1,keepdims=True)
        claim[...,0]=0.
        nets.append(claim)
    confirmed=np.minimum.reduce(nets)
    level=STEPS[np.argmax(confirmed,axis=-1)]
    return dict(level=level,value=confirmed.max(-1),direct=np.minimum.reduce(direct),scores=confirmed)


def prepare(t,stage,source,version='evidence',loader=None):
    ctx=context(t,stage,loader=loader or READERS[source],flat=version=='flat',
        method=version if version in ('uniform','log') else 'raw',
        mode='blind'if version=='blind' else 'context',shuffled=version=='shuffle',
        rule='proper'if version=='proper' else DEFAULT)
    z,h=ctx['z'],ctx['h']
    if version=='no_clock':clock=1.
    else:clock=similarity(lead(z),past_lead(t,z,h),1.)
    w=ctx['pre']['weights']*clock
    masks=periods(h['times'],h['end'],version!='single')
    discount=0. if version in ('blind','gross')else .5 if version=='soft'else 1.
    parts=stable(w,h['reward'],h['null'],masks,discount)
    prior=np.array([(.25+.75*d['score'])**.5 if d['goal']>=0 else 1. for d in ctx['defs']])
    permitted=np.asarray([d['status']in ('dynamic','search')for d in ctx['defs']])
    score=parts['value']*prior
    score[:,~permitted]=-np.inf
    return dict(ctx,source=source,score=score,periods=masks,discount=discount,space=w,quote=parts)


def route(ctx,key):
    if ctx['source']=='word':return choose(ctx,'open' if key=='free' else key)
    return select(ctx,dict(agent='expert',auto='robot').get(key,key))


def after(ctx,col,valid):
    h=ctx['h']
    q=ctx['current'][np.arange(len(col)),col]-ctx['z']['p'].mean(0)
    rate=np.zeros(len(col))
    for c in np.unique(col[valid]):
        shot=np.flatnonzero((col==c)&valid)
        match=similarity(q[shot],h['observed'][:,c],POST)
        w=ctx['space'][shot]*match*h['valid'][None,:,c]
        result=stable(w,h['reward'][:,c],h['null'][:,c],ctx['periods'],ctx['discount'])
        rate[shot]=result['level']
    return rate


def revise_one(ctx,col,ask,mode='normal'):
    z=ctx['z'];v=ctx['v']
    positions=np.arange(len(col))
    attempted,issued,seen,ok=publication(ctx,col,ask)
    rate=after(ctx,col,ok)
    if mode=='always':rate=ok*.25
    if mode=='pre':rate=ctx['quote']['level'][positions,col]*ok
    if mode=='keep':rate*=0.
    q,b=ctx['current'][positions,col],v['blind'][positions,col]
    if mode=='masked':q=b
    if mode in ('paired','previous'):
        old=priors(z)
        rate*=ok[old]&(old>=0)
        if mode=='previous':q=q[old];b=b[old]
    p=revise(z['p'],q,b,rate,ctx['method'])
    repeat=lambda v:np.broadcast_to(v,z['pred'].shape).copy()
    trial=dict(p=p,pred=posterior(z,p),asked=repeat(attempted),observed=repeat(seen),
        request=repeat(np.where(issued,col,-1)),step=repeat(rate)*np.any(p!=z['p'],axis=-1))
    strict(z,trial)
    return trial


def study(t,stage):
    out={}
    for source in READERS:
        main=prepare(t,stage,source)
        z=main['z']
        if out:np.testing.assert_array_equal(out['routine']['p'],z['p'])
        out['routine']=absent(z)
        prefix=source+'_'
        for tag in TARGETS:
            col,ask=route(main,tag)
            key=prefix+tag
            out[key]=revise_one(main,col,ask)
            out[key+'_all']=revise_one(main,col,ask|True)
            for mode in ('always','pre','keep','masked','paired','previous'):
                out[key+'_'+mode]=revise_one(main,col,ask,mode)
            for control in ('auto','target','history','public'):
                cand=route(main,control)[0]
                clock=same_cost(main,col,ask,cand)
                out[key+'_time_'+control]=revise_one(main,cand,clock)
        for variant in LEVELS[1:]:
            flow=prepare(t,stage,source,variant)
            for tag in TARGETS:
                col,ask=route(flow,tag)
                out[prefix+variant+'_'+tag]=revise_one(flow,col,ask)
                if variant=='blind':
                    out[prefix+'same_title_'+tag]=revise_one(flow,*route(main,tag))
    return out


def diagnosis():
    f=ROOT/'complete.json'
    spec=dict(data=recipe('cal'),text=sha(value_shared.stamp('cal')),program=sha(Path(__file__)))
    if f.exists():
        assert read(f)['spec']==spec
        return
    tic=monotonic();rows=[]
    for t in TASKS:
        for stage in ('early','fit','cal'):
            z,a,defs=obtain(t,stage)
            y=training(t)[z['ix']]
            for offset in (False,True):
                keep=(z['start']>z['times'])==offset
                if not keep.any():continue
                m=metrics(z,y[keep],z['pred'][:,keep],z['p'][:,keep])
                rows.append(dict(task=t,stage=stage,offset=offset,n=int(keep.sum()),
                   correct=float((z['pred'][:,keep]==y[keep]).mean()),macro=m['macro_f1'],
                   p_last=z['p'][:,keep,-1].mean(),actual_last=(y[keep]==z['p'].shape[-1]-1).mean()))
    publish(f,dict(spec=spec,summary=table(ROOT/'lags.csv',rows),utc=utc(),seconds=monotonic()-tic))


def run(stage):
    cfg=dict(inputs=recipe(stage),text=[sha(value_shared.stamp(s))for s in (*phases(stage),stage)],
        controls=[sha(Path(m.__file__))for m in (value_shared,value_credit,value_news)],
        program=sha(Path(__file__)),split=FRACTION,seed=SEED)
    freeze(TRIAL,stage,cfg,study,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=(*STAGES,'diagnose'))
    a=cli.parse_args()
    if a.action=='diagnose':diagnosis()
    else:run(a.action)

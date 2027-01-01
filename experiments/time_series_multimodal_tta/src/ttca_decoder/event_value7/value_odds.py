"""A paid search has two possible factual replies in a covering report, plus an exact missing state.

Match both the public forecast and the anticipated frequency of the reported event. Opening a
perfectly anticipated report has zero ex-ante value. Neither the topic nor the search gate is allowed
to use this origin's document before paying for the request.
"""
from value_antecedent import (HOME,OUT,END,SIGN,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
       monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,
       training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,
       BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,terms,STATION,
       ARTICLE,VIEW,MIN,LEVELS,MEASURES,MAXIMUM,KEYS,periods,current,FOLLOW,BILLS,prior,performance,KEYS_,
       previous_indices,score,CONTRACT,frequency,re,groups,series,residual,feedback,prepare,select,match,
       VERSIONS,TOL,project)
from value_foilworth import fast
import value_antecedent,value_lexicon

FOLDER=HOME/'coupling'
WRITERS=(*VERSIONS,'single','ranked','equal_size','broad','frequent','same_count','local')
STAGES=('fit','cal','review')
DEPLOY=STAGES[1:]
PENALTY=1.
SPAN=3
REFERENCE='trained'
AUTOMATIC='ranked'
CLIP=.01
CELLS=('past','emission','fit','theta','weight','vocab')


def coupling(p,mu,theta):
    """Log odds shifts for the requested class on mention and non-mention.

    Let v=P(hit|other). Then P(hit|class)=v exp(theta)/(1+v expm1(theta)).
    Enforce their mixture mu. The log likelihood ratios differ by exactly theta.
    """
    assert np.all((mu>0)&(mu<1))and np.all((p>=0)&(p<=1))
    assert np.all((theta>=0)&(theta<=BOUND+TOL))
    w=np.expm1(theta)
    a=1.+w*(p-mu)
    v=2.*mu/(a+np.sqrt(a*a+4.*mu*(1.-p)*w))
    miss=-np.log1p(v*w)
    hit=theta+miss
    assert np.all(hit>=-TOL)and np.all(miss<=TOL)
    return hit,miss


def increment(p,shift):
    """Update directly in probability space to preserve zero and near-zero original mass."""
    factor=np.exp(shift)
    return p*factor/(p*factor+1.-p)


def posterior_(p,focus,change):
    w=np.ones_like(p)+np.eye(p.shape[-1])[focus]*np.expm1(change[...,None])
    a=p*w
    q=a/a.sum(-1,keepdims=True)
    return np.where((abs(change)<=TOL)[...,None],p,q)


def evidence(x,mask):
    """One affirmative hit suffices. Absence requires all named fields and an existing edition."""
    if not len(mask):return np.full(len(x),np.nan)
    a=x[:,mask]
    yes=np.any(a>0,axis=-1)
    return np.where(yes,1.,np.where(np.isfinite(a).all(1),0.,np.nan))


@lru_cache(7)
def outline(t):
    rows=library(t);all_=list(groups(t))
    meta=[]
    for j,r in enumerate(rows):
        i=all_.index(series(r))
        for c in range(len(SPEC[t]['classes'])):
            meta.append(dict(column=j,group=i,focus=c,series=series(r),code=r['code'],kind=r['kind'],
                             title=r['title']))
    return meta


@lru_cache(7)
def authored(t):
    h,_=history(t,'fit');records=library(t);output=[]
    single={}
    for j,r in enumerate(records):
        x=r['normal'][h['ix']]
        freq,q=prepare(x,h['context'],h['p'],h['y'])
        single[j]=q
    for item in outline(t):
        j,c,i=item['column'],item['focus'],item['group'];word=records[j]['tokens']
        terms_=feedback(t)[item['series']]
        order={w['term']:w['score'][c]for w in terms_}
        subset=[k for k,s in enumerate(word)if s in order]
        selected={}
        for v in VERSIONS:
            status,raw,linked=select(t,i,c,v)
            selected[v]=[k for k,s in enumerate(word)if s in linked]
        ranked=sorted(subset,key=lambda k:(-order[word[k]],k))
        positive=[k for k in ranked if order[word[k]]>0.]
        freq=sorted(subset,key=lambda k:next(u for u,s in enumerate(terms_)if s['term']==word[k]))
        local=sorted(range(len(word)),key=lambda k:-single[j][k,c])
        count=len(selected[REFERENCE])
        selected.update(single=positive[:1],ranked=positive[:SPAN],equal_size=positive[:count],
             broad=positive[:6],frequent=freq[:SPAN],same_count=ranked[:count],
             local=[k for k in local if single[j][k,c]>0.][:SPAN])
        output.append(selected)
    return output


@lru_cache(30)
def material(t,channel='normal'):
    rows=library(t)
    words=authored(t);columns=[]
    for v in WRITERS:
        for item,choices in zip(outline(t),words,strict=True):
            r=rows[item['column']]
            columns.append(evidence(r.get(channel,r['normal']),choices[v]))
    return np.column_stack(columns)


def inputs(t,s):
    h,z=history(t,s)
    rows=outline(t)
    focus=np.tile(np.array([r['focus']for r in rows]),len(WRITERS))
    m=len(rows)
    return h,z,focus,m


def estimation(h,x,test,c):
    y=np.eye(h['p'].shape[-1])[h['y']][:,c]
    p=h['p'][:,c]
    ok=np.isfinite(x)
    rates=residual(h['context'],x,np.vstack([h['context'],test]),ok)
    mu=rates[:len(x)]
    expected=rates[len(x):]
    # Estimate a conditional log odds ratio with a unit information prior toward independence.
    signal=np.where(ok,x-mu,0.)
    score_=np.sum(signal*(y-p),axis=0)
    information=np.sum(ok*p*(1.-p)*mu*(1.-mu),axis=0)
    valid=(ok.sum(0)>=MIN)&(np.nansum(x,axis=0)>0)&(np.nansum(1.-x,axis=0)>0)
    theta=np.where(valid,score_/(PENALTY+information),0.).clip(0.,BOUND)
    evidence_=np.stack([ok.sum(0),np.nansum(x,axis=0),score_,theta,information,valid],axis=0)
    return expected.clip(CLIP,1.-CLIP),evidence_


def stamp(s):return FOLDER/s/'complete.json'


def settings(s):
    return dict(code=sha(Path(__file__)),raw=sha(END),generation=sha(SIGN),stage=s,
        inputs=[sha(Path(m.__file__))for m in (value_antecedent,value_lexicon)],
        writers=list(WRITERS),penalty=PENALTY,clip=CLIP,span=SPAN,epsilon=TOL,cap=BOUND,
        seed=SEED,seeds=list(SEEDS),eligibility=sorted(eligible()))


def compute(t,s):
    h,z,c,m=inputs(t,s)
    x=material(t);ix=z['ix'];pre=previous_indices(h,z)
    assert max(h['end'])<min(z['times'])and np.all(data(t)['times'][pre]<z['times'])
    mu,coef=estimation(h,x[h['ix']],controls(z),c)
    if t not in eligible():coef[CELLS.index('theta')]=0.
    def restore(a):return a.reshape(len(a),len(WRITERS),m).transpose(1,0,2)
    return dict(mu=restore(mu),fit=restore(coef),c=c[:m],seen=restore(x[ix]),
          past=restore(x[pre]),strict=restore(material(t,'strict')[ix]),
          excerpt=restore(material(t,'excerpt')[ix]),ids=z['ids'],ix=ix,pre=pre)


def run(stages):
    for s in stages:
        f=stamp(s);cfg=settings(s)
        if f.exists():
            for t in TASKS:load(t,s)
            continue
        assert not (OUT/'frozen.json').exists()
        files={};tic=monotonic()
        for t in TASKS:
            note=f.parent/(t+'.json');p=note.with_suffix('.npz')
            if not note.exists():
                dt=monotonic();a=compute(t,s)
                if not p.exists():save_npz(p,**a)
                else:
                    with np.load(p,allow_pickle=False)as saved:
                        for k in a:np.testing.assert_array_equal(a[k],saved[k])
                publish(note,dict(settings=cfg,file=sha(p),layout=outline(t),choices=authored(t),
                              seconds=monotonic()-dt,utc=utc()))
            r=read(note);assert r['settings']==cfg and sha(p)==r['file']
            files[t]=sha(note)
            print(utc(),s,t,len(r['layout']),round(monotonic()-tic,2))
        publish(f,dict(settings=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def load(t,s):
    f=stamp(s);r=read(f);n=f.parent/(t+'.json');p=n.with_suffix('.npz');q=read(n)
    assert r['settings']==q['settings']==settings(s)and sha(n)==r['files'][t]and sha(p)==q['file']
    with np.load(p,allow_pickle=False)as src:a=dict(src)
    z=state(t,s)
    for k in ('ix','ids'):np.testing.assert_array_equal(a[k],z[k])
    assert q['layout']==outline(t)
    return a|dict(layout=q['layout'],choices=q['choices'])


def messages(z,d,v):
    # Operate on each incumbent seed separately, before opening the requested receipt.
    j=WRITERS.index(v);c=d['c'];p=z['p'][:,:,c];mu=d['mu'][j]
    theta=d['fit'][j,CELLS.index('theta')]
    hit,miss=coupling(p,mu,theta)
    np.testing.assert_allclose(mu*increment(p,hit)+(1.-mu)*increment(p,miss),p,atol=1.e-10)
    return mu,theta,hit,miss


def open_(z,d,v='trained',channel='seen',design='coherent'):
    mu,theta,hit,miss=messages(z,d,v)
    choice=WRITERS.index(v)
    flag=d[channel][choice];found=np.isfinite(flag)
    if design=='positive':miss=0.
    elif design=='negative':hit=0.
    elif design=='naive':hit=theta;miss=-theta
    elif design=='empty':hit=miss=0.
    elif design=='reverse':hit,miss=miss,hit
    elif design!='coherent':raise ValueError(design)
    shift=np.where(found,np.where(flag==1.,hit,miss),0.)
    shift=np.broadcast_to(shift,(*z['pred'].shape,len(d['c'])))
    return shift,found,flag


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=STAGES);run(p.parse_args().stages)

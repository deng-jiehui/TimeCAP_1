"""Credit on held-forward training forecasts. Demand gains against abstention and stale releases."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_proceeds import outcomes,KEYS,periods
from value_rehearse import current,role
import value_immediate,value_proceeds,value_rehearse

HERE=ROOT/'earnings'
FIELDS=(*KEYS,'stale','stale_f','paired','second','first','valid','touch','npaired','timepos','timeneg')
THRESH=1.e-9
LEXICAL=('body:past','body:theory','body:scramble','body:contrast')


def profit(z,delta,ok,y):
    p=z['p'][:,ok,None,:]
    q=moved(p,delta[ok])
    change=q-p
    residual=np.eye(q.shape[-1])[y][None,:,None]-p
    g=(change*(residual-.5*change)).sum(-1).mean(0)
    return np.where(reach(z)[ok,None],g,0.)


def settle(t,s,q,style):
    z,d=load(t,q);ok=z['end']<limit(t,s)
    assert np.any(ok)and max(z['end'][ok])<limit(t,s)
    y=training(t)[z['ix'][ok]]
    delta,now=changes(d,style)
    past,seen=changes(d,style,1)
    base=outcomes(z,y,delta,now,ok)
    alternative=outcomes(z,y,past,seen,ok)
    a=profit(z,delta,ok,y);b=profit(z,past,ok,y)
    np.testing.assert_allclose(base[:,KEYS.index('g')],a.sum(0),atol=1.e-9)
    np.testing.assert_allclose(alternative[:,KEYS.index('g')],b.sum(0),atol=1.e-9)
    paired=(now&seen)[ok]&reach(z)[ok,None]
    v=(a-b)*paired
    left,right=np.array_split(a,2)
    touch=np.ptp(delta[ok],axis=-1)>THRESH
    use=touch&reach(z)[ok,None]
    side=role(z,delta.transpose(1,0,2))[:,ok].T
    gain_pos=np.where(side>0.,v,0.).sum(0)
    gain_neg=np.where(side<0.,v,0.).sum(0)
    row=np.column_stack((base,b.sum(0),alternative[:,KEYS.index('f')],v.sum(0),
              right.sum(0),left.sum(0),np.full(len(base),ok.sum()),use.sum(0),
              paired.sum(0),gain_pos,gain_neg))
    assert row.shape[1]==len(FIELDS)and np.isfinite(row).all()
    return row


def file(s):return HERE/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),models=list(STYLES),seed=SEED,seeds=list(SEEDS),scope=sorted(eligible()),
         fields=list(FIELDS),previous=[sha(sensors(q))for q in periods(s)],stage=s,
         dependencies=[sha(Path(m.__file__))for m in (value_immediate,value_proceeds,value_rehearse)])


def build(s):
    tic=monotonic();f=file(s);spec=cfg(s)
    if f.is_file():
        for t in TASKS:report(t,s)
        return
    assert not (OUT/'frozen.json').is_file()
    files={};rows=[]
    for t in TASKS:
        p=f.parent/(t+'.npz');q=p.with_suffix('.json')
        if not q.exists():
            start=monotonic()
            past=periods(s);_,d=load(t,past[0])
            x=np.zeros((len(past),len(STYLES),len(d['options']),len(FIELDS)))
            if t in eligible():
                for a,before in enumerate(past):
                    for i,style in enumerate(STYLES):x[a,i]=settle(t,s,before,style)
            if not p.is_file():save_npz(p,scores=x)
            else:
                with np.load(p,allow_pickle=False)as src:np.testing.assert_array_equal(x,src['scores'])
            publish(q,dict(cfg=spec,options=d['options'],file=sha(p),seconds=monotonic()-start,utc=utc()))
        note=read(q)
        assert note['cfg']==spec and sha(p)==note['file']
        files[t]=sha(q)
        with np.load(p,allow_pickle=False)as src:x=src['scores']
        for k,q_ in enumerate(periods(s)):
            for i,style in enumerate(STYLES):
                for j,v in enumerate(note['options']):
                    if style=='joint'and v['k']:continue
                    rows.append(dict(task=t,stage=q_,method=style,j=j,label=v['title'],test=v['text'],
                            repeated=v['repeat'],**dict(zip(FIELDS,x[k,i,j],strict=True))))
        print(utc(),t,len(note['options']),round(monotonic()-tic,2))
    publish(f,dict(cfg=spec,files=files,table=table(f.with_suffix('.csv'),rows),utc=utc(),
                   seconds=monotonic()-tic))


@lru_cache(14)
def report(t,s):
    f=file(s);p=f.parent/(t+'.npz');q=p.with_suffix('.json')
    m=read(f);r=read(q)
    assert m['cfg']==r['cfg']==cfg(s)and sha(q)==m['files'][t]and sha(p)==r['file']
    with np.load(p,allow_pickle=False)as src:x=src['scores']
    return x,r['options']


@lru_cache(80)
def prices(t,s,style=BASIC):
    x,options=report(t,s)
    v=x[:,STYLES.index(style)]
    numbers={k:v[:,:,i].sum(0)for i,k in enumerate(FIELDS)}
    for k in ('f','stale_f'):
        numbers[k]=(v[:,:,FIELDS.index(k)]*v[:,:,FIELDS.index('valid')]).sum(0)/numbers['valid'].clip(min=1)
    for k in ('g','paired','f','first','second'):
        numbers['all_'+k]=(v[:,:,FIELDS.index(k)]>EPS).all(0)
    repeat=np.array([o['repeat']for o in options])
    query=np.array([o['k']==0 or style!='joint'for o in options])
    top=np.array([o['origin']not in LEXICAL for o in options])
    initial=load(t,periods(s)[0])[1]
    stable=initial['stable']
    if style=='joint':stable=np.ones_like(stable)
    return numbers,dict(repeat=repeat,allow=query,neutral=top,stable=stable),options


def worth(t,s,style=BASIC,rule='paired',only_extra=True):
    x,mask,opts=prices(t,s,style)
    allow=mask['allow']&mask['neutral']
    if only_extra:allow&=~mask['repeat']
    positive=(x['g']>THRESH)&(x['alter']>0)
    sharp=(x['f']>THRESH)
    clock=(x['paired']>THRESH)&(x['g']>x['stale']+THRESH)
    gross=x['g']
    if rule=='proper':pass
    elif rule=='decision':positive&=sharp
    elif rule=='track':
        positive&=x['all_first']&x['all_second']
    else:
        positive&=clock
        gross=np.minimum(x['g'],x['paired'])
        if rule=='paired':pass
        elif rule=='aligned':positive&=sharp
        elif rule=='hold':positive&=mask['stable']
        elif rule=='robust':positive&=mask['stable']&sharp
        elif rule=='common':positive&=x['all_first']&x['all_second']
        elif rule=='win':positive&=x['fix']>x['harm']
        elif rule=='safe':positive&=x['all_g']&x['all_paired']&mask['stable']&sharp
        else:raise ValueError(rule)
    # Bound the score of a single extreme receipt. All options include every unmodified forecast.
    value=gross/(1.+np.sqrt(x['v']))
    return np.where(positive&allow,value,0.)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY)
    build(p.parse_args().stage)

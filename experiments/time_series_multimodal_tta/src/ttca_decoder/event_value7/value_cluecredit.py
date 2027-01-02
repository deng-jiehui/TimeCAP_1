"""Earlier experience for the joint catalogue and open news writer, with credit for each contribution."""
from value_cluepast import (np,Path,SEED,SEEDS,TASKS,sha,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,lru_cache,vi,prior,info,eligible,part,offset,menu,NAME,TURN,VALID,CHECK,FOUNDATION,
     LATER,FOLDER,STORE,baseline,path,FIELD,PUBLIC,DECLINE,vectors,scope,matrix,learned,bank,PRICES,
     FIXED,HIST,DUAL,WHOLE,UNAIDED,PRESET,programs,schema,lookup,TRAIN,checkpoint,DEFAULT,COLD,
     DIRECT,BELIEF,INVERSE,ACTIONS,GUIDED,pay,forecast,write_file,history,mark)
from value_dayanswer import WARMUP,MAXIMUM,take,apply,learn
from value_daylessons import memory,CARD
from value_cluestory import ISSUER,TEXT,TOPIC,QUOTE,BOTH,score,values,config as questions,doc
import value_clueorder,value_cluepast,value_cluestory,value_wirecheck,value_dayanswer
import value_wirepages as news
from value_wirecheck import UNION,available,project


FIXED_TEXT=FOLDER/'feedback'
SNAPSHOT=FIXED_TEXT/'complete.json'
METER='measure'
WRITER='article'
COMBINE='together'
EARLY='original'
REFER='automatic'
READS=(METER,WRITER,COMBINE,EARLY,REFER)
VERSION='sum if compatible, bounded, disagreement keeps prior'
PORTION=104


def joint(b,a,m,u):
    """No directional vote about an outcome not under consideration. Never coerce a conflict."""
    assert m.shape==u.shape and len(a)==len(b)==len(m)
    def amount(h):return h[np.arange(len(b)),b]-h[np.arange(len(a)),a]
    clash=amount(m)*amount(u)<0.
    raw=np.where(clash[:,None],0.,m+u)
    result=raw/np.maximum(1.,np.max(np.abs(raw),axis=-1,keepdims=True)/MAXIMUM)
    assert np.all(abs(result.sum(-1))<1.e-8)
    return result,clash


def marginal(w,m,c):
    # Shapley value of two deliveries on the same forecast. The empty coalition is always worth zero.
    return (w+c-m)/2.,(m+c-w)/2.


def old(t,k):return take(available(t,part(k))[UNION],offset(t,k))


def setup():
    return dict(module=sha(Path(__file__)),stage=TURN,seed=SEED,seeds=list(SEEDS),rule=VERSION,max=MAXIMUM,
           records=sha(mark(GUIDED)),memory=sha(CARD),score=sha(score(ISSUER,FOUNDATION)),
           wire=sha(news.score(FOUNDATION)),system=[sha(Path(v.__file__))for v in
           (value_clueorder,value_cluepast,value_cluestory,value_wirecheck,value_dayanswer,news)])


def story(t):
    h=values(ISSUER,FOUNDATION,t,questions)
    return take(h,offset(t,TURN))


def play(t):
    z=prior(t,TURN)
    mod=learn(prior(t,WARMUP),project(old(t,WARMUP),slice(len(DEFAULT))))
    revised=story(t)
    base=old(t,TURN)
    agent=apply(z,revised,mod)
    auto=apply(z,base,mod)
    num=history(t,GUIDED)
    np.testing.assert_equal(z['ids'],num['ids'])
    a=agent['shift'][:,TEXT.index(BOTH)]
    m=num['shift'][:,ACTIONS.index(BELIEF)]
    x,clash=joint(*forecast(z),m,a)
    key=news.actions(FOUNDATION)
    y=auto['shift'][:,key.index(WHOLE)]
    ctrl=auto['shift'][:,key.index(FIXED)]
    decisions=np.stack([m,a,x,y,ctrl],axis=1)
    reward=pay(z,decisions)
    v=reward['brier']
    w,h=marginal(v[:,1],v[:,0],v[:,2])
    np.testing.assert_allclose(w+h,v[:,2],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(v[:,0],num['brier'][:,ACTIONS.index(BELIEF)],rtol=0.,atol=1.e-12)
    assert np.max(np.abs(decisions[~reward['active']]),initial=0.)<1.e-7
    return dict(ids=z['ids'],end=z['end'],shift=decisions,conflict=clash,writer=w,meter=h,
        **{key:reward[key]for key in ('active','net','brier')})


def package(t,d):
    if t not in eligible():return []
    earlier=memory()[t]
    q=baseline()[t]
    new=story(t)
    trace=value_cluestory.data(ISSUER,FOUNDATION,t,questions)
    local=history(t,GUIDED)
    names=scope(t)[0];out=[]
    assert len(earlier)==len(d['end'])and max(d['end'])<prior(t,VALID)['times'].min()
    for i,j in enumerate(offset(t,TURN)):
        x=earlier[i];uid=x['id'];s=q[uid][NAME]
        assert x['available']==int(d['end'][i])and uid==d['ids'][i]
        short=s['raw'][:190]
        phrase=TEXT.index(BOTH)
        excerpt=''
        if new['match'][i,phrase]>=0:
            a=doc(trace,j,phrase)
            excerpt=' '.join(a['excerpt'].split())[:PORTION]
        idx=ACTIONS.index(DIRECT)
        position=int(local['field'][i,idx])
        assert position==s['field']
        observation=names[position]if position>=0 else ''
        publication=int(local['stamp'][i,idx])
        assert publication<int(trace['times'][j])and new['stamp'][i,phrase]<trace['times'][j]
        support=('not ordered'if position<0 else 'no release'if not publication
            else 'insufficient history'if not local['ready'][i,idx]else 'direction agreed'if local['agree'][i]
            else 'direction challenged'if local['disagree'][i]else 'flat')
        # These descriptions use older returned text and the reader, without that day’s outcome.
        rating=new['rating'][i,phrase]
        mark_=('not ordered'if s['status']not in (FIELD,PUBLIC)else 'no answer'if not rating.sum()
               else 'off target'if rating.argmax()==len(rating)-1 else 'inconclusive'if rating.argmax()==len(rating)-2
               else 'directional')
        out.append(dict(id=uid,through=int(d['end'][i]),state=s['status'],request=short,
              quantity=observation,delivery=support,passage=excerpt,reading=mark_,
              active=d['active'][i].tolist(),conflict=bool(d['conflict'][i]),
              reply_gain=d['brier'][i].tolist(),reply_net=d['net'][i].tolist(),
              writer=float(d['writer'][i]),meter=float(d['meter'][i])))
    return out


def files(t):return FIXED_TEXT/(t+'.json'),STORE/'credit'/(t+'.npz')


def summary(t,d):
    return [dict(task=t,method=k,total=len(d['end']),active=int(d['active'][:,j].sum()),
                gain=float(d['brier'][:,j].sum()),net=float(d['net'][:,j].sum()),
                clash=int(d['conflict'].sum()))for j,k in enumerate(READS)]


def lock():
    tic=monotonic();cfg=setup()
    if not SNAPSHOT.exists():
        menu_=dict();rows=[]
        for t in TASKS:
            f,p=files(t)
            if not f.exists():
                h=play(t)
                lessons=package(t,h)
                write_file(p,h)
                publish(f,dict(cfg=cfg,records=lessons,totals=summary(t,h),data=sha(p)))
            z=read(f);assert z['cfg']==cfg and z['data']==sha(p)
            menu_[t]=sha(f);rows.extend(z['totals'])
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(SNAPSHOT,dict(cfg=cfg,files=menu_,table=table(SNAPSHOT.with_suffix('.csv'),rows),
           utc=utc(),seconds=monotonic()-tic))
    v=read(SNAPSHOT)
    assert v['cfg']==cfg and v['table']==sha(SNAPSHOT.with_suffix('.csv'))


@lru_cache(7)
def episodes(t):
    f,p=files(t)
    a=read(SNAPSHOT)
    assert a['cfg']==setup()and a['files'][t]==sha(f)
    return read(f)['records']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['lock']);p.parse_args()
    lock()

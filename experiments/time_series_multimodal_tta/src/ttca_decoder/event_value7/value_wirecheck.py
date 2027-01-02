"""Would the original requests have benefited from more dated coverage? Strict earlier-reader replay."""
from value_wirepages import (np,Path,sha,digest,read,publish,table,monotonic,utc,lru_cache,
        ArgumentParser,TASKS,SEED,SEEDS,BASE,ROOT,HISTORY,STUDY,SILO,
        ORIGINAL,ARCHIVE,UNION,PROPOSE,PRESET,FOUNDATION,LATER,STATIC,TEST,actions,
        replay,reading,score,mark,info,suppliers)
from value_dayanswer import (SPLITS,WARMUP,TURN,VALID,CHECK,SPEC,join,merge,take,part,
        write_file,offset,prior,stack,learn,paid,profile,ratings_,scores_file)
from value_daytrade import record,fraction,evaluate_actions
import value_wirepages,value_daytrade,value_dayanswer

DONE=STUDY/'transfer.json'
MODES=(ORIGINAL,UNION,ARCHIVE)
HOLD='frozen_reader'
OWN='own_reader'


def project(v,j):
    return {k:a[:,j]for k,a in v.items()}


def combine(old,wiki,m):
    assert old.keys()==wiki.keys() and m.ndim==2
    answer={}
    for k,x in old.items():
        y=wiki[k]
        assert x.shape==y.shape and x.shape[:2]==m.shape
        answer[k]=np.where(m.reshape((*m.shape,)+(1,)*(x.ndim-2)),y,x)
    return answer


@lru_cache(14)
def available(t,s):
    r=replay(t,s);m=read(score(s));p=score(s).parent/(t+'.json')
    assert m['cfg']==reading(s,TEST) and m['files'][t]==sha(p)
    b=read(p)
    assert b['cfg']==m['cfg']and digest([b['claims'],b['scores']])==b['sha']
    np.testing.assert_equal(b['ids'],r['ids'])
    actions_=actions(s)
    keys=np.full(r['page'].shape,'',dtype='U64')
    scores=np.zeros((*keys.shape,len(SPEC[t]['classes'])*2+2))
    for i,row in enumerate(b['claims']):
        for tag,query in row.items():
            j=actions_.index(tag)
            keys[i,j]=query
            scores[i,j]=b['scores'][query]
    np.testing.assert_equal(keys!='',r['page']>=0)
    np.testing.assert_allclose(scores.sum(-1),(keys!='').astype(float),atol=1.e-8)
    wiki=dict(key=keys,rating=scores,stamp=r['page_at'],match=r['page'],news=r['page']>=0)
    parent=suppliers(s)
    raw=merge(*(ratings_(label,t,s,f)for label,f,g in parent))
    order=sum((f(label,s)['labels']for label,f,g in parent),[])
    old=project({k:raw[k]for k in ('key','rating','stamp','match')},[order.index(a)for a in actions_])
    np.testing.assert_equal(old['match'],r['match'])
    old['news']=np.zeros(keys.shape,bool)
    joint=combine(old,wiki,r['replaces'])
    assert np.array_equal(joint['key']!='',(wiki['key']!='')|(old['key']!=''))
    return {ORIGINAL:old,UNION:joint,ARCHIVE:wiki}


def subset(t,k,mode,base=False):
    h=take(available(t,part(k))[mode],offset(t,k))
    return project(h,slice(len(STATIC)))if base else h


def fit(t,k,scope):
    previous=SPLITS[:SPLITS.index(k)]
    return learn(stack(*(prior(t,v)for v in previous)),
                 join(*(subset(t,v,scope,True)for v in previous)))


def assess(t,mode,how):
    assert how in (HOLD,OWN)and mode in MODES
    data={};counts=[];history=[]
    source=ORIGINAL if how==HOLD else mode
    for k in (TURN,VALID,CHECK):
        arms=actions(part(k))
        model=fit(t,k,source)
        h=subset(t,k,mode);z=prior(t,k)
        v=paid(t,k,h,model)
        if k==TURN:coef=np.ones((len(arms),2))
        else:coef=fraction(history,len(arms))
        u=evaluate_actions(z,v,coef)
        for name,x in dict(key=h['key'],stamp=h['stamp'],news=h['news'],specific=v['specific'],
             shift=v['shift'],raw_net=v['net'],raw_gain=v['brier'],active=u['active'],
             net=u['delta'],gain=u['gain'],amount=coef).items():
            data[k+'_'+name]=x
        for j,arm in enumerate(arms):
            count=lambda x:int(x[:,j].sum())
            news=h['news']
            counts.append(dict(task=t,period=k,mode=mode,reader=how,arm=arm,n=len(z['ids']),
                got=count(v['hit']),new=count(news),specific=count(v['specific']),direct=count(v['specific']&news),
                raw_gain=float(v['brier'][:,j].sum()),raw_net=float(v['net'][:,j].sum()),slope=float(model['slope']),
                active=count(u['active']),taken=count(u['active']&news),gain=float(u['gain'][:,j].sum()),
                net=float(u['delta'][:,j].sum())))
        a=subset(t,k,source,True)
        history.append(record(a,paid(t,k,a,model)))
    return data,counts


def spec():
    return dict(files=[sha(mark(s))for s in HISTORY],reader=[sha(score(s))for s in HISTORY],
       reference=[sha(scores_file(label,s))for s in HISTORY for label,f,g in suppliers(s)],
       source=[sha(Path(m.__file__))for m in (value_wirepages,value_daytrade,value_dayanswer)],
       code=sha(Path(__file__)),modes=list(MODES),seed=SEED,seeds=list(SEEDS),
       fit='earlier automatic requests only',periods=list(SPLITS))


def audit():
    tic=monotonic();cfg=spec()
    if not DONE.exists():
        total=[];files={}
        for t in TASKS:
            f=STUDY/'comparison'/(t+'.json');p=SILO/'comparison'/(t+'.npz')
            if not f.exists():
                d={};records=[]
                for mode in MODES:
                    for how in ((HOLD,)if mode==ORIGINAL else (HOLD,OWN)):
                        h,r=assess(t,mode,how)
                        d.update({mode+'_'+how+'_'+k:v for k,v in h.items()})
                        records.extend(r)
                write_file(p,d)
                publish(f,dict(cfg=cfg,rows=records,data=sha(p)))
            v=read(f)
            assert v['cfg']==cfg and v['data']==sha(p)
            files[t]=sha(f);total.extend(v['rows'])
            print(utc(),t,len(v['rows']),round(monotonic()-tic,2),flush=True)
        publish(DONE,dict(cfg=cfg,files=files,table=table(DONE.with_suffix('.csv'),total),
                   seconds=monotonic()-tic,utc=utc()))
    v=read(DONE)
    assert v['cfg']==cfg and v['table']==sha(DONE.with_suffix('.csv'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args()
    audit()

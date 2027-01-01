"""Isolate source drift from reader drift. Keep every search and revalue the exact returned observations."""
from value_contracts import (TASKS,SEED,SEEDS,OUT,Path,read,sha,Counter,digest,np,utc,table,publish,ArgumentParser,
      load,config,prepare,priors,posterior,absent,strict,publication,lead,review_calibration,training,freeze,
      TRIAL as PRIOR,COMPARE,DEPLOY,condition,phases,REG,lru_cache,EPS,same_cost,AREA)
from value_response import (store,combined,literal,features,topics_at,correction,subject,STAGES,stamp as released)
from value_valid import protect,history,monotonic
from value_nooffer import choice,act,match
from value_trials import mark,result,pick
from unittest.mock import patch
import value_contracts,value_valid,value_nooffer

TRIAL='anchored'
STYLES=('one','several','direct','local','global','hours','others','mean','scramble')
TARGET=AREA/'preserve'


def material(z,documents):
    index=combined()
    claims=[literal(index,uid)for uid in z['ids']]
    rows=[]
    for i,key,text,g,source in zip(*(documents[k]for k in ('i','key','body','topic','source')),strict=True):
        fields={}
        if source=='temporal':fields=features(key)
        if source=='printed':
            r=index['facts'][claims[i][key,text]]
            assert subject(r)==g
            fields=r['fields']
        rows.append(dict(i=i,topic=g,fields=fields))
    return rows


def recode(t,z,d,styles=STYLES):
    rows=material(z,d)
    books=[topics_at(t,'fit',q)for q in (False,True)]
    payload={}
    with patch.object(history,'choices',protect):
        for v in styles:
            shift,ok,seen=correction(z,rows,books[int(v=='scramble')],v)
            payload.update({v:shift,v+'_ok':ok,v+'_observed':seen})
    return payload


def token(t,s):return TARGET/s/(t+'.json')


def identity(t,s):
    return dict(t=t,s=s,input=sha(released(s)),baseline=sha(released('fit')),
          contents=sha(Path(__file__)),guard=sha(Path(value_valid.__file__)),keys=list(STYLES))


def chronicle(t,s):
    assert s in DEPLOY
    start=monotonic()
    z,a,defs,d=load(t,s)
    dest=token(t,s);f=dest.with_suffix('.npz')
    cfg=identity(t,s)
    if not dest.is_file():
        assert not (OUT/'frozen.json').exists()
        result_=recode(t,z,d)
        same=((result_['one']==d['one']).all(-1))
        info=dict(rows=len(same),moved=int((~same).sum()),lost=int((~d['one_ok']&result_['one_ok']).sum()),
                new=int((d['one_ok']&~result_['one_ok']).sum()))
        data=store(f,dict(ids=z['ids'],**result_))
        publish(dest,dict(spec=cfg,data=data,counts=info,utc=utc(),seconds=monotonic()-start))
        print(utc(),s,t,info)
    r=read(dest)
    assert r['spec']==cfg and r['data']==sha(f)
    with np.load(f,allow_pickle=False)as fp:items=dict(fp)
    np.testing.assert_array_equal(items.pop('ids'),z['ids'])
    return z,a,defs,dict(d,**items)


@lru_cache(21)
def fixed(t,s):
    return load(t,s)if s=='fit'else chronicle(t,s)


def step(z,delta,truth):
    """One regularized, signed likelihood update on a fixed forecast contrast from earlier releases."""
    p=z['p'].mean(0)
    target=np.eye(p.shape[-1])[truth]
    mu=(p*delta).sum(-1)
    gradient=((target-p)*delta).sum()
    hessian=(p*delta**2).sum()-(mu**2).sum()
    assert hessian>=-EPS
    return np.clip((gradient+REG)/(max(hessian,0.)+REG),0.,2.)


def retention(t,s,d,style):
    # Old, retrieved articles only. One vote at most per topic/decision, never per query.
    seen=set()
    logs={}
    for part in phases(s):
        z,_,_,old=fixed(t,part)
        first=fixed(t,s)[0]['times'].min()
        y=training(t)[z['ix']]
        for j in np.flatnonzero(old[style+'_ok']):
            i=old['i'][j]
            topic=old['topic'][j]
            if z['end'][i]>=first or (topic,z['ids'][i])in seen:continue
            seen.add((topic,z['ids'][i]))
            logs.setdefault(topic,[]).append((z['p'][:,i],y[i],old[style][j]))
    rates={}
    for g,entries in logs.items():
        p,y,delta=map(np.asarray,zip(*entries))
        rates[g]=step(dict(p=p.transpose(1,0,2)),delta,y)
    return np.array([rates.get(g,0.)for g in d['topic']])


@lru_cache(14)
def adapt(t,s):
    z,a,defs,d=fixed(t,s)
    if s=='fit':return z,a,defs,d
    factor=retention(t,s,d,'one')
    return z,a,defs,dict(d,one=d['one']*factor[:,None],one_ok=d['one_ok']&(factor>EPS))


def held(ctx,previous):
    # A pure reading intervention, with exactly the earlier accepted quantity and the earlier request.
    req=previous['request']
    assert np.array_equal(req,np.broadcast_to(req[:1],req.shape))
    i=np.arange(req.shape[1])
    col=req[0]
    ok=ctx['ok'][i,col]&(col>=0)
    step_=previous['step']*ok
    p=condition(ctx['z']['p'],ctx['signal'][i,col],step_)
    update=dict(previous,p=p,pred=posterior(ctx['z'],p),step=step_*np.any(p!=ctx['z']['p'],axis=-1))
    strict(ctx['z'],update)
    return update


def suite(t,s):
    saved=result(PRIOR,t,s)
    out={'routine':pick(saved,'routine')}
    primary=prepare(t,s,loader=fixed)
    np.testing.assert_array_equal(saved['ids'],primary['z']['ids'])
    for label in COMPARE:
        base=pick(saved,label)
        out['changed_'+label]=base
        out['held_'+label]=held(primary,base)
        col,ask=choice(primary,label)
        out[label]=act(primary,col,ask)
        np.testing.assert_array_equal(out[label]['request'],base['request'])
        for mode in ('no_decline','previous','paired','ignore'):
            out[label+'_'+mode]=act(primary,col,ask,mode)
        alt=choice(primary,'auto')[0]
        out[label+'_at_auto']=act(primary,alt,match(primary,col,ask,alt))
    for version in (*STYLES[1:],'proper','consistent','adapt'):
        ctx=prepare(t,s,'one' if version=='adapt'else version,loader=adapt if version=='adapt'else fixed)
        for label in COMPARE:
            out[version+'_'+label]=act(ctx,*choice(ctx,label))
    return out


def run(s):
    for t in TASKS:fixed(t,s)
    cfg=dict(prior=sha(mark(PRIOR,s)),policy=config(s),program=sha(Path(__file__)),
            coverage=sha(Path(value_nooffer.__file__)),reader=[sha(token(t,s))for t in TASKS])
    freeze(TRIAL,s,cfg,suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    run(p.parse_args().stage)

"""Price the current issue using an explicit coupled replacement. Report every tried issuer."""
from value_analogs import (TASKS,SEED,SEEDS,SPEC,OUT,ROOT,np,data,Path,read,sha,MARK,load,utc,monotonic,
           publish,table,digest,ArgumentParser,lru_cache,defaultdict,stats,training,vote,MIN,state,
           limit,openings,reviewed,flag,posterior)
from value_prospect import moved,summary
from value_skills import logits,adjust
from value_assimilate import previous
import value_analogs
OPERATIONS=('current','nearest','center','power','scale')


def change(d,method):
    issued=d['actual']
    mu=d['reference']
    x=logits(issued)-logits(mu)
    if method=='nearest':x=logits(d['exemplar'])-logits(mu)
    elif method=='center':x=logits(issued)-logits(d['exemplar'])
    elif method=='power':x=2.*x
    elif method=='scale':
        # Approximate a single joint standard deviation in the probability simplex, without extreme odds.
        s=(d['sd']**2).sum(-1,keepdims=True)**.5
        x=(issued-mu)/np.maximum(s,.025)
    elif method!='current':raise ValueError(method)
    return np.where(d['available'][None,:,None],adjust(x),0.)


def feedback(t,s,part):
    z,versions=openings(t,part)
    if not versions:return []
    cut=limit(t,s)
    ok=z['end']<cut
    y=training(t)[z['ix'][ok]]
    assert len(y)>0 and max(z['end'][ok])<cut
    p=z['p'][:,ok];rows=[]
    d=load(t)
    for j,row in versions.items():
        active=row['available'][ok]
        for how in OPERATIONS:
            delta=change(row,how)[:,ok]
            now=moved(p,delta)
            info=summary(z,ok,y,p,now,active)
            rows.append(dict(task=t,source=j,name=str(d['records'][j,-1]),mode=how,part=part,n=len(y),
                             trained_end=int(z['end'][ok].max()),cutoff=int(cut),**info))
    return rows


def settings(s):
    return dict(inputs=[sha(flag(u))for u in previous(s) if u!='early'],code=sha(Path(__file__)),
          forest=sha(Path(value_analogs.__file__)),seeds=list(SEEDS),seed=SEED,phase=s,methods=list(OPERATIONS))


def note(s):return ROOT/s/'outcomes.json'


def run(s):
    path=note(s);cfg=settings(s);tick=monotonic()
    if path.is_file():
        assert read(path)['config']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    events=[]
    for t in TASKS:
        for prior in previous(s):
            if prior=='early':continue
            group=feedback(t,s,prior)
            events.extend(group)
            for how in OPERATIONS:
                kept=[r for r in group if r['mode']==how and r['f']>0 and r['brier']>0 and r['spent']>=MIN]
                if kept:print(t,prior,how,len(kept),[(r['source'],round(r['f']*100,2),
                             round(r['brier'],3))for r in kept])
    publish(path,dict(config=cfg,ledger=table(path.with_suffix('.csv'),events),entries=events,
                sha=digest(events),utc=utc(),seconds=monotonic()-tick))


@lru_cache(2)
def history(s):
    d=read(note(s))
    assert d['config']==settings(s) and d['sha']==digest(d['entries'])
    return d['entries']


def prices(t,s,kind='current',mode='joint'):
    by_id=defaultdict(list)
    for d in history(s):
        if d['task']==t and d['mode']==kind:
            assert d['trained_end']<d['cutoff']==limit(t,s)
            by_id[d['source']].append(d)
    prices={}
    for j,earlier in by_id.items():
        if len(earlier)!=len(previous(s))-1:continue
        if min(q['spent']for q in earlier)<MIN:continue
        g=min(q['brier']/q['n']for q in earlier)
        f=min(q['f']for q in earlier)
        if mode=='joint':v=g if f>0 else 0.
        elif mode=='probability':v=g
        elif mode=='classification':v=f
        elif mode=='any':v=1.
        else:raise KeyError(mode)
        if v>0:prices[j]=v
    return prices


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    run(p.parse_args().stage)

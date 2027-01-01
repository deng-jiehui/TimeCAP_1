"""Freeze matched sets of earlier, settled observations for a nonlinear prior/header/body comparison."""
from value_incontext import (np,read,sha,Path,publish,training,stamp as pilot,state,SEEDS,SEED,digest,
         HOME,OUT,TASKS,ArgumentParser,STAGES,table,monotonic,utc,lru_cache,store,DTYPE)
from value_surprise import (coordinates,principal,MIN,history,unique,combined,joint,
              data,DB,closing,sqlite3,Vectors,stamp as checkpoint)
import value_incontext,value_surprise

FOLDER=HOME/'examples'
CAP=16
VIEWS=('blind','full','literal','text')
MINIMUM=MIN


def selected(old,g):
    ids=np.flatnonzero(old['group']==g)
    new={}
    seen=set()
    # One example per time and publisher. Prefer latest release and break ties by the stable body hash.
    for j in sorted(ids,key=lambda i:(old['ix'][i],-old['time'][i],old['passage'][i])):
        uid=old['ix'][j]
        body=old['passage'][j]
        if body not in seen and uid not in new:
            new[uid]=j;seen.add(body)
    return np.array(list(new.values()),int)


def merge(values,x,u):
    if values is None:return x,u
    a,b=values
    if not a.shape[1]:return x,u
    return np.column_stack([x,a]),np.column_stack([u,b])


def combine(fields):
    raw=fields['values']
    if raw is not None and raw[0].shape[1]>CAP:
        # Compress high-dimensional numeric tables without identifying tasks or supervised columns.
        raw=principal(raw[0],raw[1],np.ones(len(raw[0])),rank=CAP)
    shared=merge(fields['heading'],*fields['when'])
    return dict(header=shared,content=fields['text'],numeric=raw)


def record(group,t,old,now,ctx,lookup):
    hist=selected(old,group)
    pos=np.flatnonzero(now['group']==group)
    y=training(t)[old['ix'][hist]]
    meta=dict(task=t,source=group,n=len(hist),new=len(pos),labels=np.bincount(y).tolist(),
              completed=False,reason='support')
    k=data(t)['p'].shape[-1]
    if len(hist)<MINIMUM:return meta,None
    if len(set(y))<k:return dict(meta,reason='single or missing outcome'),None
    assert len(set(old['ix'][hist]))==len(hist) and len(set(old['passage'][hist]))==len(hist)
    # All examples used to define coordinates, source availability and PCA are older than the new queries.
    d=data(t)
    assert max(d['end'][old['ix'][hist]])<min(d['times'][now['ix'][pos]])
    fields,ok=coordinates(old,now,hist,pos,lookup,combined()['facts'],d['times'])
    blocks=combine(fields)
    saved=dict(history=old['ix'][hist],query=now['ix'][pos],pos=pos,coded=ok)
    for name,pair in blocks.items():
        a,b=pair if pair is not None else (np.empty((len(hist),0)),np.empty((len(pos),0)))
        assert np.isfinite(a).all()and np.isfinite(b).all()
        saved['past_'+name]=a.astype(DTYPE)
        saved['now_'+name]=b.astype(DTYPE)
    return dict(meta,completed=True,reason=''),saved


def inputs(t,d,view):
    z=state(t)
    x=z[d['history']]
    u=z[d['query']]
    labels=training(t)[d['history']]
    assert np.isfinite(x).all()and np.isfinite(u).all()
    assert view in VIEWS
    for k in ('header','content','numeric'):
        if k=='numeric'and view not in ('literal','full'):continue
        if k=='content'and view not in ('text','full'):continue
        x,u=merge((d['past_'+k],d['now_'+k]),x,u)
    return x.astype(DTYPE),labels,u.astype(DTYPE)


def stamp(stage):return FOLDER/stage/'complete.json'


def recipe(stage):
    return dict(program=sha(Path(__file__)),reader=sha(Path(value_incontext.__file__)),
           native=sha(Path(value_surprise.__file__)),forecast=sha(checkpoint(stage)),pilot=sha(pilot('fit')),
           stage=stage,min_support=MINIMUM,cap=CAP,seeds=list(SEEDS),seed=SEED)


def build(stage,lookup):
    tic=monotonic()
    f=stamp(stage);spec=recipe(stage)
    if f.exists():
        assert read(f)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    files={};rows=[]
    for t in TASKS:
        ctx,old,now=history(t,stage)
        models=[]
        for g in sorted(set(now['group'])):
            q=f.parent/t/(digest(g)[:18]+'.npz')
            flag=q.with_suffix('.json')
            if not flag.exists():
                meta,pack=record(g,t,old,now,ctx,lookup)
                publish(flag,dict(spec=spec,report=meta,sha=store(q,pack)if pack else ''))
            done=read(flag)
            assert done['spec']==spec and done['report']['source']==g
            if done['sha']:assert done['sha']==sha(q)
            models.append(dict(input=q.name,check=sha(flag)));rows.append(done['report'])
        files[t]=models
        print(stage,t,'eligible panels',sum(r['completed']for r in rows if r['task']==t),
                'seconds',round(monotonic()-tic,1))
    publish(f,dict(spec=spec,tasks=files,counts=table(f.parent/'counts.csv',rows),seconds=monotonic()-tic,utc=utc()))


def available(stage):
    f=stamp(stage)
    r=read(f)
    assert r['spec']==recipe(stage)
    for t in TASKS:
        for entry in r['tasks'][t]:
            dest=f.parent/t/entry['input'];flag=dest.with_suffix('.json')
            assert entry['check']==sha(flag)
            meta=read(flag)
            if not meta['sha']:continue
            assert meta['sha']==sha(dest)
            with np.load(dest,allow_pickle=False)as group:record_=dict(group)
            yield t,meta['report']['source'],record_


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True)) as sql:
        v=Vectors(sql)
        for s in p.parse_args().stages:build(s,v)

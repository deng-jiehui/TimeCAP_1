"""Reuse the first draft and vary only order of subjects or quantities. No predictions or labels."""
from value_inquiry import (SEED,SEEDS,TASKS,Path,sha,read,publish,digest,table,utc,monotonic,np,Counter,
      ArgumentParser,lru_cache,WAVE,APPEND,WAVES,folder,DRAFT,seal,setup,SCOUT,handles,roster,compose,
      memory,prepare,write,jobs_path,done_path,vi,storage,META,parse,token,titles,fetch,config,
      quantitative,institution)
import value_inquiry

STEP='reorder'
FIELDS='measures'
ENTITIES='subjects'
BOTH='both'
MODES=(FIELDS,ENTITIES,BOTH)


def swapped(r,kind):
    m,o=handles(r['t'],r['service'])
    fields=list(m.values());units=list(o.values())
    if kind in (FIELDS,BOTH):fields.reverse()
    if kind in (ENTITIES,BOTH):units.reverse()
    return '\n'.join([*setup(r),'Measurement index:','; '.join(fields),
             'Records:','; '.join(units),SCOUT])


def jobs(w):
    items={t:{}for t in TASKS}
    for t in TASKS:
        for key,r in roster(w,t).items():
            prompt=compose(r)
            assert swapped(r,DRAFT)==prompt
            options={}
            for k in MODES:
                other=swapped(r,k)
                if other!=prompt and other not in options.values():options[k]=other
            items[t][key]=options
    return items


def configuration(w):
    return dict(version=sha(Path(__file__)),wave=w,initial=sha(folder(w)/'initial.json'),
        origin=config(w),roles=list(MODES),seed=SEED,seeds=list(SEEDS))


def run(w,physical=None,only=False):
    root=folder(w);cfg=configuration(w)
    batch=prepare(root,STEP,cfg,lambda:jobs(w))
    f=jobs_path(root,STEP);x=read(f)
    print(utc(),w,x['size'],x['distinct'],x['longest'],flush=True)
    if not only:return write(done_path(root,STEP),f,batch,cfg,physical)


@lru_cache(2)
def candidates(w):
    answers=run(w);initial=seal(w)
    out=[]
    for old in initial:
        t,i=old['t'],str(old['slot'])
        r=roster(w,t)[i];done=answers[t][i]
        lookup={swapped(r,k):v for k,v in done.items()}
        lookup[compose(r)]=old['response']
        for k in MODES:
            raw=lookup[swapped(r,k)]
            why,a,b=parse(raw)
            out.append(r|dict(arm=k,response=raw,status=why,topic=a,terms=b,
                    previous=old['answer'],prior=old['metric']))
    return out


@lru_cache(2)
def terms(w):
    v=titles(w)
    for r in candidates(w):
        if r['status']=='ok':v.update([token(r['topic']),token(r['terms'])])
    return sorted(v)


def tag(w):return 'subject_order_'+w


def settings(w):
    return dict(job=configuration(w),answers=sha(done_path(folder(w),STEP)),terms=digest(terms(w)),
             model=vi.EMB.name)


def embed(w,physical):
    # ustc physical 0/1 is CUDA logical 2/3. The cached encoder validates RTX 3090 before loading.
    assert physical in (0,1)
    with storage():vi.ingest(tag(w),terms(w),physical,settings(w))


def finish(w):
    f=folder(w)/'order.json';v=candidates(w)
    cfg=settings(w)|dict(vectors=sha(META/(tag(w)+'.json')))
    if not f.exists():
        vectors=fetch(tag(w),terms(w),settings(w))
        rows=[]
        for r in v:
            t,s=r['t'],r['service'];m,o=handles(t,s)
            records=memory(t,s)[0]['terms']
            fwd=quantitative(t,s,r['topic'],vectors)if r['status']=='ok'else -1
            k=institution(t,s,fwd,r['terms'],vectors)if fwd>=0 else -1
            i=records[k]['unit']if k>=0 else -1
            before=records[r['previous']]['unit']if r['previous']>=0 else -1
            order=list(o)
            if r['arm']in (ENTITIES,BOTH):order.reverse()
            rows.append(r|dict(metric=fwd,answer=k,entity=i,former=before,changed=i!=before,
                       different=fwd!=r['prior'],first=int(order[0]==i),count=len(order)))
        publish(f,dict(cfg=cfg,rows=rows,table=table(f.with_suffix('.csv'),rows),key=digest(rows),utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['key']==digest(a['rows'])and a['table']==sha(f.with_suffix('.csv'))
    return a['rows']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('group',choices=WAVES)
    p.add_argument('mode',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1));v=p.parse_args()
    if v.mode in ('prepare','compute'):
        if v.mode=='compute':assert v.physical in (0,1)
        run(v.group,v.physical,v.mode=='prepare')
    elif v.mode=='embed':embed(v.group,v.physical)
    else:
        for k in MODES:
            rows=[r for r in finish(v.group)if r['arm']==k and r['count']>1]
            print(k,len(rows),*[sum(int(r[j])for r in rows)for j in ('changed','different','first')])

"""A four-way corpus intervention. Hold submitted wording, budgets, encoder and passage scoring fixed."""
from value_meetingbook import (np,Path,read,sha,SEED,SEEDS,TASKS,PATH,SHELF,INDEX,publish,table,utc,
     digest,ArgumentParser,monotonic,lru_cache,Counter,DAY,LIFE,TRAIN,info,FOUNDATION,LATER,
     allowed,canonical,vi,META,PROOF,MARK,VECTORS,PHASES,article,record,segment,deliver,matrices,
     offsets,covers,index,corpus)
from value_daylookup import (PRESET,schema,programs,write_file,STATIC,lookup,highest,checkpoint,
      support,portion,LIMIT_CHARS,TEST,REVISION,SYSTEM)
import value_wirepages as news
import value_cluestory as early
import value_cluetrial as later
import value_meetingbook,value_daylookup

ROOT=PATH/'returns'
STORE=SHELF/'returns'
OLD='initial'
EXPAND='extra'
LONG='longer'
BOTH='joint'
MODES=(OLD,EXPAND,LONG,BOTH)
REPORT=0
SUMMARY=1
RELEASE=2
MISSING=-1
GROUPS=(REPORT,SUMMARY,RELEASE)
TRACE=('requests','match','stamp','strength','scans','page','page_at','page_sim','page_count')


def proposal(s):
    if s==FOUNDATION:return early.ISSUER,early.config,early.requests,early.TEXT
    assert s==LATER
    return later.STUDY,later.config,later.requests,later.ARMS_TEXT


def labels(s):
    a=STATIC+proposal(s)[3]
    assert len(set(a))==len(a)
    return a


def cfg(s):
    a,_,_,_=proposal(s)
    return dict(seed=SEED,seeds=list(SEEDS),stage=s,actions=list(labels(s)),modes=list(MODES),
        catalogue=sha(MARK),weights=sha(VECTORS),original=sha(news.mark(s)),active=sha(early.mark(a,s)),
        vectors=[sha(checkpoint(label,s))for label in (PRESET,a)],program=sha(Path(__file__)),
        sources=[sha(Path(m.__file__))for m in (early,later,value_meetingbook,news,value_daylookup)])


def first(t,s):
    label,spec,_,_=proposal(s);v=early.data(label,s,t,spec)
    old=news.replay(t,s)
    np.testing.assert_equal(old['ids'],v['ids'])
    np.testing.assert_equal(old['times'],v['times'])
    np.testing.assert_equal(old['actions'][:len(STATIC)],STATIC)
    np.testing.assert_equal(v['actions'],labels(s)[len(STATIC):])
    merged={k:np.concatenate([old[k][:,:len(STATIC)],v[k]],axis=1)for k in TRACE}
    return merged|dict(ids=v['ids'],times=v['times'])


def keys(s):
    label,spec,work,_=proposal(s)
    a=lookup(PRESET,s,schema,programs)[1];b=lookup(label,s,spec,work)[1]
    for k in a.keys()&b.keys():np.testing.assert_equal(a[k],b[k])
    return a|b


def earlier(rows,original,materials):
    # Same text may have been released more than once. Keep the latest valid occurrence.
    ids=covers(rows,materials['first'])
    if not len(ids):return ids
    keys=materials['key']
    _,first=np.unique(keys[ids],return_index=True)
    ix=ids[np.sort(first)]
    return ix[~np.isin(keys[ix],keys[original])]


def best(candidates,positions,vectors,q):
    if not len(candidates):return None
    ind=positions[candidates]
    assert (ind>=0).all()
    pick,sim=highest(vectors[ind],q)
    return candidates[pick],sim


def basic(d):
    supplied=news.replaces(d['match'],d['strength'],d['page'],d['page_sim'])
    hit=np.where(supplied,d['page'],d['match'])
    return dict(index=hit,clock=np.where(supplied,d['page_at'],d['stamp']),
          source=np.where(hit<0,MISSING,np.where(supplied,SUMMARY,REPORT)).astype(np.int8),
          score=np.where(supplied,d['page_sim'],d['strength']),cost=d['page_count']+d['scans'])


def prefer(buffer,i,j,source,candidates,x,at):
    if not len(candidates):return
    buffer['cost'][i,j]+=len(candidates)
    k,sim=x
    valid=(buffer['index'][i,j]<0)|(sim>buffer['score'][i,j])
    cols=j[valid];ix=k[valid]
    buffer['index'][i,cols]=ix;buffer['source'][i,cols]=source
    buffer['clock'][i,cols]=at[ix]
    buffer['score'][i,cols]=sim[valid]


def verify(z,h,slots):
    assert np.array_equal(z['ids'],slots['ids'])
    for a in MODES:
        d=h[a]
        present=d['index']>=0
        np.testing.assert_equal(present,d['source']!=MISSING)
        np.testing.assert_equal(present,d['clock']>0)
        np.testing.assert_equal(present,d['cost']>0)
        assert not present[z['requests']==''].any()
        assert np.all(d['clock']<z['times'][:,None])
        if a!=OLD:
            yes=h[OLD]['index']>=0
            assert np.all(d['score'][yes]>=h[OLD]['score'][yes])
            assert not (yes&~present).any()
            assert not (d['cost']<h[OLD]['cost']).any()
    for mode in (OLD,LONG):assert not (h[mode]['source']==RELEASE).any()
    assert np.all(h[BOTH]['cost']>=np.maximum(h[LONG]['cost'],h[EXPAND]['cost']))


def search(t,s,vs):
    d=first(t,s);n,m=d['requests'].shape;u=record()['rows'][s][t]
    base=basic(d);h={k:{key:v.copy()for key,v in base.items()}for k in MODES}
    g=index();ref,original,foreign,extra=matrices()
    cuts=offsets();archive=corpus()
    at=np.repeat([x['published']for x in archive],np.diff(cuts))
    ptr,ix=support(t,portion(s))
    take=info(t,s)['source']
    mapping=ref[g['key']];issued=g['issued'][g['owner']]
    for i,slots in enumerate(u['slots']):
        j=np.flatnonzero(d['requests'][i]!='')
        if not len(j)or not(slots['extra']or slots['long']):continue
        q=np.stack([vs[v]for v in d['requests'][i,j]])
        k=take[i];previous=ix[ptr[k]:ptr[k+1]]
        p=earlier(slots['extra'],previous,g)
        if len(p):
            found=best(p,mapping,original,q)
            stamps=g['issued'][g['owner'][p]]
            # The selected passage must use its own verified issue time.
            assert np.all(stamps<d['times'][i])
            for name in (LONG,BOTH):
                prefer(h[name],i,j,REPORT,p,found,issued)
        for name,admit in ((EXPAND,'short'),(BOTH,'long')):
            candidates=covers(slots[admit][::-1],cuts)
            if len(candidates):prefer(h[name],i,j,RELEASE,candidates,best(candidates,foreign,extra,q),at)
    verify(d,h,u)
    results=[]
    for mode in MODES:
        row=h[mode]
        for j,choice in enumerate(labels(s)):
            changed=(row['index']!=base['index'])|(row['source']!=base['source'])
            results.append(dict(task=t,period=s,method=choice,mode=mode,n=n,
                 submitted=int((d['requests'][:,j]!='').sum()),candidates=int(row['cost'][:,j].sum()),
                 delivered=int((row['index'][:,j]>=0).sum()),changed=int(changed[:,j].sum()),
                 extended=int((changed[:,j]&(row['source'][:,j]==REPORT)).sum()),
                 added=int((row['source'][:,j]==RELEASE).sum())))
    c=dict(ids=d['ids'],times=d['times'],query=d['requests'])
    c.update({k:np.stack([h[x][k]for x in MODES],axis=1)for k in base})
    return c,results


def paths(t,s):return ROOT/s/(t+'.json'),STORE/s/(t+'.npz')
def mark(s):return ROOT/(s+'.json')


def run(s):
    config=cfg(s);g=mark(s);tic=monotonic()
    if not g.exists():
        v=keys(s);files={};rows=[]
        for t in TASKS:
            f,p=paths(t,s)
            if not f.exists():
                d,summary=search(t,s,v)
                write_file(p,d)
                publish(f,dict(cfg=config,checksum=sha(p),stats=summary))
            a=read(f)
            assert a['cfg']==config and a['checksum']==sha(p)
            files[t]=sha(f);rows+=a['stats']
            print(utc(),s,t,round(monotonic()-tic,1),flush=True)
        publish(g,dict(cfg=config,table=table(g.with_suffix('.csv'),rows),
                files=files,seconds=monotonic()-tic,utc=utc()))
    b=read(g)
    assert b['cfg']==config and b['table']==sha(g.with_suffix('.csv'))


@lru_cache(14)
def receipts(t,s):
    f,p=paths(t,s);h=read(f);b=read(mark(s))
    assert b['cfg']==cfg(s)and sha(f)==b['files'][t]and sha(p)==h['checksum']
    with np.load(p,allow_pickle=False)as v:return dict(v)


def publication(source,idx):
    assert source in GROUPS and idx>=0
    if source==REPORT:return article(idx)
    if source==SUMMARY:return news.return_(idx)
    return deliver(idx)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)

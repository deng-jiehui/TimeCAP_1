"""A single mixed catalogue of typed, dated reports. Aligned means a period or a prefix, never a label."""
from value_fieldwork import (OUT,CACHE,SETUP,TASKS,DAY,SEED,SEEDS,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,lru_cache,np,data,save_npz,AREA,H,locations,REGIONS,
       reports,labels,GUIDANCE,WEATHER,PUBLIC,QUOTE,VX,SPC,WORDS,SERVICES,archive,parse_issue,
       mark as parent,ROOT,ROW,CONTRACT,frequency,select)
from value_assimilate import state,history,limit,controls,training,normal,previous,posterior
from value_arrival import MARK as GUIDE
from value_bundles import NOTE
import value_fieldwork,value_bundles,value_arrival
from copy import deepcopy

SHELF=AREA/'sheets'
MARK=SHELF/'complete.json'
MIN=24
STAGES=('fit','cal','review')
CREDENTIALS={GUIDANCE:'forecast for each hour after the decision',
    WEATHER:'an observation sequence strictly before the decision',
    PUBLIC:'a series of already released official weekly observations',
    QUOTE:'the hourly path of an instrument prior to the decision',
    VX:'a curve from nearest to sixth monthly maturity. Settlement changes are in volatility points',
    SPC:'a public map covering part of the future interval. Risk levels 1 through 6 start at general thunder'}
AXIS={GUIDANCE:'prospective',SPC:'interval',QUOTE:'retrospective',WEATHER:'retrospective',
      PUBLIC:'retrospective',VX:'term structure'}


def extras(t,service):
    u=data(t);d=archive(service)
    for i,uid in enumerate(u['ids']):
        for k in d['views'].get(uid,[]):
            doc=d['docs'][k]
            assert k==digest(doc)and 0<doc['when']<u['times'][i]
            yield i,k,doc


def extend(t):
    old=reports(t,'from_now')
    bank={key:deepcopy(old[key])for key in labels(t)}
    u=data(t);n=len(u['ids'])
    maps={}
    for key,d in bank.items():
        d['supporting']=np.full(n,'','U64')
        d['weight']=(d['time']>0).astype(int)
        d['width']=d['inside'].shape[1]
        if key[0]!=GUIDANCE:continue
        maps[key[1]]=key
        for name in ROW:d['x'][name]=np.full(d['inside'].shape,np.nan)
    for i,uid,r in extras(t,'electric'):
        key=maps.get(r['issuer'])
        if key is None:continue
        d=bank[key]
        if d['time'][i]==0:continue
        assert d['time'][i]==r['when']and r['source']['interval']==[u['times'][i],u['times'][i]+DAY]
        assert d['supporting'][i]==''
        for name,x in parse_issue(r).items():d['x'][name][i]=x
        d['supporting'][i]=uid
    for service in ('exchange','outlook'):
        for i,uid,r in extras(t,service):
            group=r['group'];key=group,r['issuer'],r['title']
            x=parse_issue(r);w=len(next(iter(x.values())))
            if key not in bank:
                bank[key]=dict(time=np.zeros(n,int),width=w,keys=np.full(n,'','U64'),
                  inside=np.zeros((n,w),bool),supporting=np.full(n,'','U64'),weight=np.zeros(n,int),
                  x={name:np.full((n,w),np.nan)for name in WORDS[group]})
            d=bank[key]
            assert not d['keys'][i] and set(d['x'])==set(x)and d['width']==w
            d['keys'][i]=uid;d['time'][i]=r['when'];d['inside'][i,:]=True
            d['weight'][i]=len(r['source']['contracts']) if group==VX else 1
            for k,v in x.items():d['x'][k][i]=v
    return bank


def information(t):
    u=data(t)
    out=dict(ix=np.arange(len(u['ids'])),ids=u['ids'],times=u['times'])
    prefix=history(t,'fit')[0]['ix']
    exposed=prefix[u['end'][prefix]<limit(t,'fit')]
    spec=[]
    for j,(k,d) in enumerate(extend(t).items()):
        assert np.all(d['time'][d['time']>0]<u['times'][d['time']>0])
        assert np.array_equal(d['time']>0,d['inside'].any(1))
        assert np.array_equal(d['time']>0,d['keys']!='')
        assert np.array_equal(d['time']>0,d['weight']>0)
        g=k[0];cols=list(WORDS[g])
        assert set(cols)==set(d['x'])
        fields=np.stack([d['x'][c]for c in cols],-1)
        assert not np.any(np.isfinite(fields[~d['inside']]))
        assert not np.any(np.isinf(fields))
        if (d['time'][exposed]>0).sum()<MIN:continue
        info=dict(key=list(k),fields=cols,axis=AXIS[g],description=CREDENTIALS[g],width=d['width'],
             document_units='printed contracts'if g==VX else 'issued reports')
        prefix_=str(len(spec))+'_'
        spec.append(info)
        for name in ('time','keys','weight','inside','supporting'):out[prefix_+name]=d[name]
        out[prefix_+'x']=fields
    return out,spec


def cfg():
    return dict(program=sha(Path(__file__)),libraries=[sha(parent(name))for name in SERVICES],
          originals=[sha(GUIDE),sha(NOTE)],clock=sha(SETUP),sources=[sha(Path(m.__file__))for m in
          (value_fieldwork,value_arrival,value_bundles)],min_support=MIN,seed=SEED)


def build():
    start=monotonic()
    if MARK.exists():
        for t in TASKS:load(t)
        return
    assert not (OUT/'frozen.json').is_file()
    files={};summary=[]
    for t in TASKS:
        f=SHELF/(t+'.npz');p=f.with_suffix('.json')
        if not p.exists():
            tic=monotonic();d,items=information(t)
            rows=[]
            for j,r in enumerate(items):
                x=d[str(j)+'_time'];g,i,title=r['key']
                rows.append(dict(task=t,item=j,name=i,kind=g,receipts=int((x>0).sum()),
                    observed=int(np.sum(d[str(j)+'_weight'])),width=r['width'],fields=len(r['fields'])))
            if f.is_file():
                with np.load(f,allow_pickle=False)as old:
                    for k,v in d.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(f,**d)
            publish(p,dict(spec=cfg(),file=sha(f),layout=items,rows=rows,utc=utc(),seconds=monotonic()-tic))
        m=read(p);assert m['spec']==cfg()and m['file']==sha(f)
        summary+=m['rows'];files[t]=sha(p)
        print(utc(),t,len(m['rows']),sum(r['receipts']for r in m['rows']),round(monotonic()-start,2))
    publish(MARK,dict(spec=cfg(),files=files,summary=table(MARK.with_suffix('.csv'),summary),
         utc=utc(),seconds=monotonic()-start))


@lru_cache(7)
def load(t):
    d=read(MARK);f=SHELF/(t+'.npz');p=f.with_suffix('.json');m=read(p)
    assert d['spec']==m['spec']==cfg()and d['files'][t]==sha(p)and m['file']==sha(f)
    with np.load(f,allow_pickle=False)as src:
        u=data(t)
        for k in ('ids','times'):np.testing.assert_array_equal(u[k],src[k])
        items=[]
        for j,a in enumerate(m['layout']):
            keep={k:src[str(j)+'_'+k]for k in ('time','keys','weight','inside','supporting','x')}
            ok=keep['time']>0
            assert np.all(keep['time'][ok]<u['times'][ok])
            items.append(a|keep)
    return items


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()

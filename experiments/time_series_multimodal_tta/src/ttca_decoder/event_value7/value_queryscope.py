"""Train the same reader on the new entities. Do not refit previously explored reports."""
from value_twincases import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,archive,Counter,base,DIRECTIONS,curriculum,
    CLOSE,TRAIN,eligible,prior,combine,indices,subset_,batches,pay,accepted,bids,possible,reserve,
    reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,RIDGE,SUPPORT_MIN,incidence,program,purchase,values,
    full,opportunities,source,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
    mark,freeze,result,pick,review_calibration,evaluate,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,PAID,
    HIDDEN,MOVED,FIT,ledger,snapshot,transition)
from value_requestfacts import FOLDER,LIBRARY,CATALOG,new,expand,LOW
import value_twincases as paired
import value_requestfacts as inventory
import value_twinorders as last
import value_twinask as old

RECEIPT=FOLDER/'verified.json'
EXTRA_DATA=LIBRARY/'outcomes'
META=FOLDER/'continuation'
MORE='new'
STORED='old'


def supplement(t):
    h=new(t)
    fields=[]
    for j,title in enumerate(h['field']):
        if h['counts'][:,j].min()<LOW:continue
        fields.append(dict(idx=[j],metric=str(title),source=str(h['origin'][j]),
                category=str(h['kind'][j]),sources=[str(h['key'][j])]))
    return dict(fields=fields,actions=source.actions(len(fields),combine(t)['p'].shape[-1]),
        through=curriculum()[t]['through'])


def numeric(t,z,m):
    v=new(t);i=indices(t,z);fields=m['fields']
    x=source.selected(v,i,np.ones((len(i),len(fields)),bool),fields)
    return values(v,i,x)


def practice(t,m):
    z=combine(t);old_=ledger(t)
    x=numeric(t,z,m)
    assert len(x)==len(z['y'])
    book=paired.window(z,x,m)
    traces=paired.all_rows(z,x,m)
    u=subset_(z,traces['index'])
    assert book['latest']<u['times'].min()
    assert np.all(traces['through']<u['times'])and u['end'].max()<prior(t,CLOSE)['times'].min()
    for k in ('ids','through','index'):np.testing.assert_equal(traces[k],old_[k])
    marks=accepted(u,traces)
    can=opportunities(u,m['actions'])
    h=marks|dict(ids=u['ids'],times=u['times'],end=u['end'],index=traces['index'],cal=traces['p'],
            through=traces['through'],can=can,signal=traces['active'],raw_gain=traces['brier'],
            raw_net=traces['net'],direction=traces['sign'],condition=traces['condition'],seen=traces['hit'],
            n=traces['n'],x=traces['x'],beta=traces['beta'],fitted=amounts(traces))
    assert not np.any(h['active']&~h['condition'])
    return h,{k:({a:b.tolist()for a,b in v.items()}if isinstance(v,dict)else v.tolist()
               if isinstance(v,np.ndarray)else v)for k,v in book.items()}


def key(t):return EXTRA_DATA/(t+'.npz')


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),original=sha(FIT),added=sha(CATALOG),
           minimum=LOW,active=ENOUGH,ridge=RIDGE,cap=MAXIMUM,parents=[sha(Path(m.__file__))
                                      for m in (paired,last,source,inventory)])


def join(a,b,block):
    # Two acquisition tables keep separate numeric columns. Only an explicit surface key can address a row.
    combined=[];fields=[];offset=[]
    for mode,book in ((STORED,a),(MORE,b)):
        start=len(fields)
        fields.extend([v|dict(table=mode,local=j)for j,v in enumerate(book['fields'])])
        combined.extend([r|dict(table=mode,local=i,measure=start+r['measure'])for i,r in enumerate(book['actions'])])
        offset.append(start)
    assert len(set((v['metric'],v['source'])for v in fields))==len(fields)
    return dict(fields=fields,actions=combined,offset=offset,through=block)


def append(a,b):
    out={}
    for k,x in a.items():
        if k in ('cal','times','end','through','ids','index'):
            np.testing.assert_equal(x,b[k])
            out[k]=x
        else:out[k]=np.concatenate([x,b[k]],axis=0 if k=='fitted'else 1)
    assert a.keys()==b.keys()
    return out


def earned(d):
    can=d['can']
    g=d['gain']*can
    s=d['delta']*can
    gain=g.sum(0)
    net=s.sum(0)
    active=d['active'].sum(0)
    return dict(support=active,opportunities=can.sum(0),seen=(can&d['seen']).sum(0),
        touched=(can&d['active']).sum(0),changed=(can&d['changed']).sum(0),
        fixes=np.maximum(s,0.).sum(0),harms=-np.minimum(s,0.).sum(0),gain=gain,net=net,
        paid=(active>=ENOUGH)&(gain>PREMIUM)&(net>=-TOL))


def report(t,m,d):
    v=earned(d)
    for i,r in enumerate(m['actions']):
        field=m['fields'][r['measure']]
        yield dict(task=t,code=i,**r,category=field['category'],title=field['metric'],
                  **{k:x[i].item()for k,x in v.items()})


@lru_cache(1)
def fit():
    expand();tic=monotonic();cfg=spec();f=RECEIPT
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};rows=[]
        for t,a in curriculum().items():
            path=META/(t+'.json');p=key(t)
            if not path.exists():
                b=supplement(t);fresh=bool(b['fields']);h=ledger(t)
                m=join(a,b,a['through']);record={};item=''
                if fresh:
                    v,record=practice(t,b)
                    h=append(h,v)
                    write_file(p,v)
                    item=sha(p)
                logs=list(report(t,m,h))
                publish(path,dict(spec=cfg,b=b,book=record,rows=logs,catalog=m,file=item))
            r=read(path)
            assert r['spec']==cfg and (not r['file']or sha(p)==r['file'])
            files[t]=sha(path);rows+=r['rows']
            print(utc(),t,len(r['rows']),Counter(v['table']for v in r['rows']if v['paid']),flush=True)
        publish(f,dict(spec=cfg,files=files,table=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
    h=read(f)
    assert sha(f.with_suffix('.csv'))==h['table']and cfg==h['spec']
    return h


@lru_cache(6)
def data(t):
    path=META/(t+'.json');assert fit()['files'][t]==sha(path)
    r=read(path);h=ledger(t)
    if r['file']:
        assert sha(key(t))==r['file']
        with np.load(key(t),allow_pickle=False)as z:h=append(h,dict(z))
    assert r['rows']==list(report(t,r['catalog'],h))
    return r,h


@lru_cache(6)
def menu(t):return data(t)[0]['catalog']


@lru_cache(6)
def tally(t):
    a,h=data(t);v=earned(h)
    additions=a['book'];b=snapshot(t)
    for name in ('first','next'):
        y=b[name]['concordance']
        v[name]=np.array(y+(additions[name]['concordance']if additions else []),float)
        assert len(v[name])==len(a['rows'])
    return v


def codes(t,a,b):
    # One eligible unit per field, with both signs side by side.
    r=menu(t)['actions']
    v=np.flatnonzero([x['a']==a and x['b']==b for x in r]).reshape(-1,2)
    for j,(x,y)in enumerate(v):
        assert r[x]['measure']==j==r[y]['measure']
        assert (r[x]['direction'],r[y]['direction'])==DIRECTIONS
    return v


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),fit()['seconds'])

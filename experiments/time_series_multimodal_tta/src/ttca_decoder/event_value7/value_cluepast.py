"""Use statements made before the observation to test the direction of an archived response, on B."""
from value_clueorder import (np,Path,SEED,SEEDS,TASKS,sha,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,lru_cache,vi,prior,info,eligible,part,offset,menu,NAME,TURN,VALID,CHECK,FOUNDATION,
     LATER,FOLDER,STORE,baseline,path,FIELD,PUBLIC,DECLINE,vectors,scope,matrix,learned,bank,PRICES,
     FIXED,HIST,DUAL,WHOLE,UNAIDED,PRESET,programs,schema,lookup,TRAIN,checkpoint)
from value_signalresponse import pay,forecast,write_file
from value_eventchange import updates
from value_changescreen import reduce
import value_clueorder,value_eventchange,value_signalresponse,value_changescreen

DEFAULT=(FIXED,HIST,DUAL)
COLD='first_draft'
DIRECT='exact'
BELIEF='consistent'
INVERSE='opposite'
FOIL='different_quantity'
SWAP='different_subject'
ACTIONS=(*DEFAULT,COLD,DIRECT,BELIEF,INVERSE,FOIL,SWAP)
ORDINARY='suggestions'
GUIDED='contracts'


@lru_cache(2)
def preset(s):return lookup(PRESET,s,schema,programs)


def existing(t,k):
    # Only metadata similarity; no access to the ordered value or the label to rank the records.
    assert k in (TURN,VALID,CHECK)
    z=prior(t,k);s=part(k)
    result=np.full((len(z['ids']),len(DEFAULT)+1),-1,int)
    if t not in eligible():return result
    a,x=preset(s);b,y=vectors(s)
    m=matrix(t);positions=np.asarray(menu()[t]['positions'])
    cache={}
    for i,j in enumerate(offset(t,k)):
        assert a[t]['ids'][j]==b[t]['ids'][j]==z['ids'][i]
        u=a[t]['work'][j];v=b[t]['work'][j]
        for col,(text,w)in enumerate([(u[r],x)for r in DEFAULT]+[(v[WHOLE if s==FOUNDATION else UNAIDED],y)]):
            if text:
                key=vi.signature(text)
                if key not in cache:cache[key]=int(positions[(m@w[key]).argmax()])
                result[i,col]=cache[key]
    return result


def mapped(t,k):
    assert k in (TURN,VALID,CHECK)
    z=prior(t,k)
    if t not in eligible():
        n,g=z['p'].shape[1:]
        return dict(shift=np.empty((n,0,g)),stamp=np.empty((n,0),int),surprise=np.empty((n,0)),
                 ready=np.empty((n,0),bool),value=np.empty((n,0)))
    h=learned(t);v=updates(t,TRAIN);ix=h[k+'_index'];j=scope(t)[1]
    np.testing.assert_equal(z['ids'],v['ids'][ix])
    stamp=v['at'][ix]
    ready=h[k+'_ready'][:,j];shift=h[k+'_shift'][:,j]
    np.testing.assert_equal(stamp>0,h[k+'_hit'][:,j])
    assert not shift[~ready].any() and np.all(stamp<z['times'][:,None])
    return dict(shift=shift,stamp=stamp,surprise=h[k+'_current'][:,j],ready=ready,value=v['x'][ix])


def alternatives(d):
    # Negative comparisons change one identifier only, cycling over the public catalogue.
    code=list(d['lookup'])
    pairs=[tuple(k.split())for k in code]
    opts=d['positions'];assert list(d['lookup'].values())==opts
    out={}
    for i,(x,y) in enumerate(pairs):
        same=next((opts[j]for j in list(range(i+1,len(opts)))+list(range(i))if pairs[j][0]==x),-1)
        peer=next((opts[j]for j in list(range(i+1,len(opts)))+list(range(i))if pairs[j][1]==y and
              d['objects'][int(pairs[j][0][1:])-1].split()[0]==d['objects'][int(x[1:])-1].split()[0]),-1)
        out[opts[i]]=(same,peer)
    return out


def verify_direction(b,a,q,axis,x):
    assert q.ndim==2 and len(axis)==len(q)
    effect=q[np.arange(len(b)),b]-q[np.arange(len(b)),a]
    # Do not force the empirical direction to agree. If no unexpected reading, do nothing.
    signed=axis*x*effect
    return signed>0.,signed<0.


def observe(z,h,choice):
    n,r=choice.shape;dim=z['p'].shape[-1]
    assert len(z['ids'])==n and choice.min()>=-1 and choice.max()<h['stamp'].shape[1]
    d={k:reduce(choice,v)for k,v in h.items()}
    have=d['stamp']>0
    assert np.all(d['stamp']<z['times'][:,None]) and not (have&(choice<0)).any()
    assert not d['ready'][~have].any()and not d['shift'][~d['ready']].any()
    assert d['shift'].shape==(n,r,dim)
    return d|dict(field=choice,hit=have)


def directed(z,d,axis,exact,keep,reverse):
    b,a=forecast(z)
    shift=d['shift'].copy()
    np.testing.assert_equal(shift[:,exact],shift[:,keep])
    np.testing.assert_equal(shift[:,exact],shift[:,reverse])
    agree,disagree=verify_direction(b,a,shift[:,exact],axis,d['surprise'][:,exact])
    shift[~agree,keep]=0.
    shift[~disagree,reverse]=0.
    return d|dict(shift=shift,agree=agree,disagree=disagree,declared=axis)


def send(t,k,role,items):
    z=prior(t,k);d=menu()[t]
    prev=history(t,ORDINARY)if k==TURN else None
    alternate=alternatives(d);v=[];direction=[];statuses=[]
    for uid in z['ids']:
        request=items[str(uid)][role]if items else dict(field=-1,axis=0,status='control')
        index=request['field'];assert (index>=0)==(request['status']==FIELD)
        f,g=alternate[index]if index>=0 else (-1,-1)
        v.append([index,index,index,f,g]);direction.append(request['axis']);statuses.append(request['status'])
    q=np.asarray(v,int)
    if prev is None:q=np.c_[existing(t,k),q]
    result=observe(z,mapped(t,k),q)
    idx=0 if prev is not None else len(ACTIONS)-5
    result=directed(z,result,np.asarray(direction),idx,idx+1,idx+2)
    edited=pay(z,result['shift'])
    result.update({key:edited[key]for key in ('brier','net','active','numerator','denominator','sign')})
    if prev is not None:
        np.testing.assert_equal(z['ids'],prev['ids'])
        for name,a in result.items():
            if a.ndim>1:result[name]=np.concatenate((prev[name],a),axis=1)
    return result|dict(ids=z['ids'],times=z['times'],status=np.array(statuses))


def report(t,d,arms):
    out=[]
    for j,m in enumerate(arms):
        indexes=d['field'][:,j]
        out.append(dict(task=t,arm=m,n=len(indexes),asked=int((indexes>=0).sum()),
                fields=len(set(indexes[indexes>=0])),received=int(d['hit'][:,j].sum()),
                supported=int(d['ready'][:,j].sum()),updated=int(d['active'][:,j].sum()),
                gain=float(d['brier'][:,j].sum()),net=float(d['net'][:,j].sum()),
                positive=int((d['net'][:,j]>0).sum()),negative=int((d['net'][:,j]<0).sum())))
    return out


def config(which):
    cfg=dict(program=sha(Path(__file__)),prior=sha(PRICES),setup=value_clueorder.config(),
       stage=TURN,signals=which,seeds=list(SEEDS),seed=SEED,queries=sha(checkpoint(PRESET,FOUNDATION)),
       code=[sha(Path(v.__file__))for v in (value_signalresponse,value_clueorder,value_changescreen,value_eventchange)])
    if which==GUIDED:cfg.update(answers=sha(path(TURN)),earlier=sha(mark(ORDINARY)))
    return cfg


def mark(key):return FOLDER/KEY_DIR/(key+'.json')
KEY_DIR='earlier'


def paths(t,key):return FOLDER/KEY_DIR/key/(t+'.json'),STORE/KEY_DIR/key/(t+'.npz')


def audit(key):
    cfg=config(key);tic=monotonic();g=mark(key)
    if not g.exists():
        records=[];files={}
        for t in TASKS:
            f,p=paths(t,key)
            if not f.exists():
                z=prior(t,TURN)
                if key==ORDINARY:
                    d=observe(z,mapped(t,TURN),existing(t,TURN))
                    h=pay(z,d['shift'])
                    d.update({k:h[k]for k in ('brier','net','active','numerator','denominator','sign')})
                    d.update(ids=z['ids'],times=z['times'])
                    arms=ACTIONS[:4]
                else:
                    d=send(t,TURN,NAME,baseline()[t])
                    prev=history(t,ORDINARY)
                    for k in ('field','shift','brier','net','hit'):
                        np.testing.assert_allclose(d[k][:,:4],prev[k],rtol=0.,atol=1e-12)
                    arms=ACTIONS
                write_file(p,d)
                publish(f,dict(cfg=cfg,rows=report(t,d,arms),data=sha(p)))
            h=read(f);assert sha(p)==h['data']and h['cfg']==cfg
            records.extend(h['rows']);files[t]=sha(f)
            print(utc(),t,round(monotonic()-tic,2),flush=True)
        publish(g,dict(cfg=cfg,files=files,table=table(g.with_suffix('.csv'),records),
            utc=utc(),seconds=monotonic()-tic))
    v=read(g)
    assert v['cfg']==cfg and v['table']==sha(g.with_suffix('.csv'))


@lru_cache(14)
def history(t,key):
    f,p=paths(t,key)
    assert read(mark(key))['files'][t]==sha(f)
    m=read(f);assert m['cfg']==config(key)and m['data']==sha(p)
    with np.load(p,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=(ORDINARY,GUIDED))
    audit(parser.parse_args().action)

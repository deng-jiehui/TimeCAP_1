"""Join paid responses by identity. One article can never have two different factual readings at one origin."""
from value_textpool import (BASE,TASKS,OUT,SEEDS,SEED,DB,Path,read,publish,table,sha,digest,utc,ALL,
       monotonic,np,Counter,defaultdict,lru_cache,ArgumentParser,closing,sqlite3,Vectors,obtain,book,
       description,receipt,store,signature,domain,header,vector_text,section,raw,parent,MATCHES,OPEN,STYLES)
from value_supplement import combined
from value_extract import COMPLETE as extraction
from value_data import data,SETUP
from value_ground import FIRST
import value_textpool,value_supplement,value_ground

DIR=BASE/'receipt'
TEXT=('doc','passage','status','time')
FIELDS=('i','ix','doc','passage','time','full','title','issuer','group','ref')
LIMIT=1500


@lru_cache(28)
def joint(t,stage):
    z,a,b=raw(t,stage)
    u,x,other=obtain(t,stage)
    np.testing.assert_array_equal(z['ids'],u['ids'])
    np.testing.assert_array_equal(z['p'],u['p'])
    old=[j for j,d in enumerate(b)if d['goal']>=0]
    ceilings=max(b[j]['goal']for j in old)+1
    defs=[b[j] for j in old]
    for d in other:
        if d['goal']>=0:
            goal=ceilings+d['goal']
            d=dict(d,goal=goal,arm=d['mode']+'_'+str(goal))
        defs.append(d)
    assert len(defs)==len(set(d['arm']for d in defs))
    out={key:np.column_stack([a[key][:,old],x[key]])for key in TEXT}
    assert (out['time']<z['times'][:,None]).all()
    # Only the five shared controls have full late and early histories, never add untrained future writers.
    for key in MATCHES:
        ja=next(i for i,r in enumerate(b)if r['arm']==key)
        jb=next(i for i,r in enumerate(defs)if r['arm']==key)
        for k in TEXT:np.testing.assert_array_equal(a[k][:,ja],out[k][:,jb])
    return z,out,defs


def literal(index,uid):
    result={}
    for group,refs in index['index'][uid].items():
        for k in refs:
            d=index['facts'][k]
            assert d['kind']==group
            assert result.setdefault((d['key'],d['passage']),k)==k
    return result


def make(t,stage,db,index):
    z,a,defs=joint(t,stage)
    access=np.full(a['doc'].shape,-1,int)
    rows=[]
    state={}
    for i,uid in enumerate(z['ids']):
        seen={}
        facts=literal(index,uid)
        r=db['views'][uid]
        assert r['task']==t and r['cut']==z['times'][i]
        allow=set(r['items'])
        for j in np.flatnonzero(a['doc'][i]!=''):
            key=a['doc'][i,j];body=a['passage'][i,j]
            assert key in allow and a['status'][i,j]=='search'
            d=db['docs'][key]
            assert d['ts']==a['time'][i,j] and d['ts']<z['times'][i]
            if (key,body)not in seen:
                if (key,body)not in state:
                    parts=[p for p in range(len(d['ranges']))if signature(section(d,p))==body]
                    assert parts
                    text=section(d,parts[0])
                    assert 0<len(text)<=LIMIT
                    state[key,body]=(signature(vector_text(d,parts[0])),signature(header(d)))
                full,title=state[key,body]
                ref=facts.get((key,body),'')
                if ref:assert index['facts'][ref]['time']==d['ts']
                group=domain(d)+' | '+d['issuer']
                seen[key,body]=len(rows)
                rows.append((i,z['ix'][i],key,body,d['ts'],full,title,d['issuer'],group,ref))
            access[i,j]=seen[key,body]
    assert np.array_equal(access>=0,a['doc']!='')
    info={key:np.asarray(v)for key,v in zip(FIELDS,zip(*rows),strict=True)}
    info.update(ids=z['ids'],access=access,names=[d['arm']for d in defs])
    n=len(rows)
    assert np.array_equal(info['ix'],z['ix'][info['i']])
    stats=dict(task=t,n=len(z['ids']),queries=int((a['status']=='search').sum()),
        distinct=n,claims=int((info['ref']!='').sum()),groups=len(set(info['group'])))
    return info,stats


def stamp(stage):return DIR/stage/'checked.json'


def recipe(stage):
    return dict(primary=sha(receipt(stage)),fields=sha(parent(stage)),labels=sha(extraction),
          code=sha(Path(__file__)),seed=SEED,budget=LIMIT,inputs=sha(SETUP),
          sources=[sha(Path(m.__file__))for m in (value_textpool,value_supplement,value_ground)])


def run(stages):
    if all(stamp(s).is_file()for s in stages):
        for s in stages:
            for t in TASKS:unique(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    db=book();idx=combined()
    for s in stages:
        tic=monotonic()
        f=stamp(s);spec=recipe(s)
        if f.exists():
            for t in TASKS:unique(t,s)
            continue
        files={};rows=[]
        for t in TASKS:
            q=f.parent/(t+'.npz')
            log=q.with_suffix('.json')
            if not log.exists():
                d,counts=make(t,s,db,idx)
                publish(log,dict(spec=spec,sha=store(q,d),stats=counts))
            rec=read(log)
            assert rec['spec']==spec and rec['sha']==sha(q)
            files[t]=rec['sha'];rows.append(rec['stats'])
            print(s,t,rec['stats']['distinct'],rec['stats']['claims'],round(monotonic()-tic,1))
        publish(f,dict(spec=spec,files=files,summary=table(f.parent/'summary.csv',rows),
                       utc=utc(),seconds=monotonic()-tic))


@lru_cache(28)
def unique(t,stage):
    f=stamp(stage);q=f.parent/(t+'.npz')
    info=read(f)
    assert info['spec']==recipe(stage) and sha(q)==info['files'][t]
    with np.load(q,allow_pickle=False)as d:out=dict(d)
    z,a,defs=joint(t,stage)
    assert [d['arm']for d in defs]==list(out['names'])
    np.testing.assert_array_equal(z['ids'],out['ids'])
    return out


if __name__=='__main__':
    c=ArgumentParser()
    c.add_argument('stages',nargs='+',choices=ALL)
    run(c.parse_args().stages)

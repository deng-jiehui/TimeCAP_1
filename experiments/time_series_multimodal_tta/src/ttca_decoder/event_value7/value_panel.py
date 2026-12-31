"""Matched historical actions. No labels included. Header-only arms have no full-text features."""
from value_data import (CACHE,OUT,PARTS,TASKS,SEEDS,SPEC,DAY,Path,targets,positions,data,limits,monotonic,
                read,publish,save_npz,sha,digest,utc,np,ArgumentParser,lru_cache,Counter)
from value_index import (DB,PROMPTS,AUTO,TARGET,TOPICS,queries,section,signature,vector_text,query)
from value_archive import archive,MARK,admit
from value_retrieve import output,records
from value_read import evidence,path as readpath,TEXT,TITLE
from replay_data import ready
import sqlite3
from contextlib import closing

PANEL=OUT/'paired'


def signature_of(stage):
    return dict(archive=sha(MARK),hits=sha(output(stage)),readings=sha(readpath(stage)),code=sha(Path(__file__)),
                arms=list(PROMPTS),seeds=list(SEEDS))


def fetch(db,text):
    key=signature(text)
    x=db.execute('SELECT embedding FROM vectors WHERE id=?',(key,)).fetchone()
    if x is None:raise KeyError(key)
    v=np.frombuffer(x[0],dtype='<f4')
    assert v.shape==(1024,)and abs(np.linalg.norm(v)-1.)<1.e-3
    return v


def assemble(stage,requests,matches,ev,history,info,db):
    def vector(s):return fetch(db,s) if s else np.zeros(1024,dtype=np.float32)
    plans=[];clocks=[];headings=[];details=[];body=[];title=[];stream=[];byline=[]
    for label in PROMPTS:
        status,q=requests[label]
        hit=matches[label]
        key=hit['article']
        mass=history[label]
        ok=bool(key)
        if ok:
            d=info[key]
            j=hit['passage']
            assert status==hit['status']=='search' and d['ts']==hit['published']
            passage=section(d,j)
            assert signature(passage)==hit['body'] and len(passage)<=1500
            post=vector(vector_text(d,j))
            name=d['title']
            kind=d['stream']
            issuer=d['issuer']
        else:
            assert not mass
            passage=issuer=kind=name=''
            post=vector('')
        for field,out in ((TEXT,body),(TITLE,title)):
            if ok:out.append(ev['raw'][mass[field]])
            else:out.append([0.]*len(SPEC[stage['task']]['classes'])+[1.])
        plans.append((q,hit['status'],key,hit['body'],name,passage))
        clocks.append([int(hit['published']),float(hit.get('score',0.))])
        stream.append(kind)
        byline.append(issuer)
        headings.append(vector(query(q)) if q else vector(''))
        details.append(post)
    values=dict(zip(('wording','status','doc','passage_id','headline','passage'),zip(*plans)))
    return dict(**values,time=np.asarray(clocks)[:,0].astype(np.int64),rank=np.asarray(clocks)[:,1],
                body=body,title=title,stream=stream,issuer=byline,queries=headings,embedding=details)


def check_arrays(z):
    assert np.array_equal(z['pred'],(z['off']+z['slope']*z['p']).argmax(-1))
    for field in (TITLE,TEXT):np.testing.assert_allclose(z[field].sum(-1),1.,atol=1.e-9)
    assert np.all(np.where(z['status']=='search',z['time']<z['times'][:,None],z['time']==0))
    assert np.array_equal(z['doc']!='',z['status']=='search')


def marker(stage):return PANEL/stage/'complete.json'


def build(stage):
    src=signature_of(stage)
    if ready(marker(stage),src):
        for t in TASKS:batch(t,stage)
        print('matched',stage)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    raw=archive()
    ev=evidence(stage)
    cases=iter(zip(targets(stage),queries(stage),records(stage),ev['rows'],strict=True))
    book={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True)) as db:
        for t in TASKS:
            ix=positions(t,stage)
            z=data(t)
            pack={k:z[k][ix]for k in ('ids','times','start','end','dates')}
            pack.update({k:z[k][:,ix]for k in ('p','off','slope','pred')},ix=ix)
            features=[]
            for i in ix:
                pair,(uid,args),lookup,row=next(cases)
                assert uid==row['id']==lookup['id']==str(z['ids'][i]) and (t,i)==pair
                r=raw['views'][uid]
                assert r['cut']==z['times'][i] and r['start']==z['start'][i] and r['end']==z['end'][i]
                for h in lookup['hits'].values():
                    if h['article']:assert admit(r,raw['docs'][h['article']])
                item=assemble(r,args,lookup['hits'],ev,row['keys'],raw['docs'],db)
                features.append(item)
            for key in features[0]:pack[key]=np.asarray([r[key]for r in features])
            check_arrays(pack)
            target=PANEL/stage/(t+'.npz')
            if target.exists():
                with np.load(target,allow_pickle=False) as current:
                    assert set(current.files)==set(pack)
                    for field,value in pack.items():np.testing.assert_array_equal(current[field],value)
                book[t]=sha(target)
            else:book[t]=save_npz(target,**pack)
            print(utc(),stage,t,len(ix),'empty',int((pack['doc']=='').sum()))
        assert next(cases,None) is None
    publish(marker(stage),dict(spec=src,files=book,utc=utc(),seconds=monotonic()-start))


@lru_cache(None)
def batch(t,stage):
    assert ready(marker(stage),signature_of(stage))
    path=PANEL/stage/(t+'.npz')
    assert sha(path)==read(marker(stage))['files'][t]
    with np.load(path,allow_pickle=False) as f:
        z=dict(f)
    assert np.array_equal(z['ix'],positions(t,stage))
    check_arrays(z)
    return z


def posterior(z,q):
    return (z['off']+z['slope']*q).argmax(-1)


def modify(z,mass,alpha):
    p=z['p']
    assert mass.shape==(p.shape[1],p.shape[-1]+1)
    delta=mass[None,:,:-1]-p*(1.-mass[None,:,-1:])
    w=np.broadcast_to(np.asarray(alpha,float),p.shape[:2])
    assert w.min()>=0 and w.max()<=1
    new=np.where(w[...,None]>0,p+w[...,None]*delta,p)
    np.testing.assert_allclose(new.sum(-1),1.,atol=1.e-9)
    assert np.all(new>=-1.e-10)
    return new,posterior(z,new)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    build(p.parse_args().stage)

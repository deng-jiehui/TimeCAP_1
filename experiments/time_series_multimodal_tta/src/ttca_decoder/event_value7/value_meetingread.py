"""Apply one shared reader only to the newly purchased periods and passages."""
from value_meetingrank import (np,Path,read,sha,SEED,SEEDS,TASKS,PATH,SHELF,publish,table,utc,
     digest,ArgumentParser,monotonic,lru_cache,Counter,TRAIN,info,FOUNDATION,LATER,allowed,
     PHASES,STATIC,write_file,LIMIT_CHARS,TEST,REVISION,SYSTEM,ROOT,STORE,OLD,EXPAND,LONG,BOTH,MODES,
     REPORT,SUMMARY,RELEASE,MISSING,GROUPS,proposal,labels,mark,receipts,publication,early,later,news)
from value_dayanswer import SPEC,join,merge,take,part,offset
from value_wirecheck import project,available,UNION
from types import SimpleNamespace
import value_meetingrank,value_bench,value_wirecheck

READER=ROOT/'reader'
SHARED=('key','stamp','match','rating','news')


def orders(h):
    changed=(h['index']!=h['index'][:,:1])|(h['source']!=h['source'][:,:1])
    assert np.all(h['index'][changed]>=0)and not changed[:,0].any()
    return changed


def tag(m,j):return f'{m}x{j}'


def deliveries(t,s):
    h=receipts(t,s);z=info(t,s);changes=orders(h)
    np.testing.assert_equal(z['ids'],h['ids'])
    rows=[]
    for i,uid in enumerate(h['ids']):
        docs={}
        for m,j in zip(*np.where(changes[i]),strict=True):
            q=publication(int(h['source'][i,m,j]),int(h['index'][i,m,j]))
            assert q['ts']==h['clock'][i,m,j]<int(z['times'][i])
            assert 0<len(q['excerpt'])<=LIMIT_CHARS
            docs[tag(m,j)]=q
        rows.append(dict(id=str(uid),cut=int(z['times'][i]),start=int(z['start'][i]),end=int(z['end'][i]),docs=docs))
    return rows


def spec(s,reading):
    return dict(input=sha(mark(s)),seed=SEED,seeds=list(SEEDS),reader=sha(Path(value_bench.__file__)),
        system=digest(SYSTEM),version=reading,model=REVISION,temperature=0.,top_p=1.,
        program=sha(Path(__file__)),rank=sha(Path(value_meetingrank.__file__)),output=1,length=LIMIT_CHARS)


def scores(s):return value_bench.key_(READER,s,TEST)


def before(t,s):
    label,f,_,_=proposal(s)
    q=early.values(label,s,t,f)
    static=project(available(t,s)[UNION],slice(len(STATIC)))
    return merge(*[{key:item[key]for key in SHARED}for item in (static,q)])


def reshape(t,v,h,payload):
    changed=orders(h)
    dims=changed.shape
    np.testing.assert_equal(v['match'],h['index'][:,0])
    np.testing.assert_equal(v['stamp'],h['clock'][:,0])
    np.testing.assert_equal(v['news'],h['source'][:,0]==SUMMARY)
    m=dims[1]
    keys=np.repeat(v['key'][:,None],m,axis=1)
    score=np.repeat(v['rating'][:,None],m,axis=1)
    for i,row in enumerate(payload['claims']):
        assert set(row)=={tag(b,j)for b,j in zip(*np.where(changed[i]),strict=True)}
        for name,code in row.items():
            b,j=map(int,name.split('x'))
            score[i,b,j]=payload['scores'][code];keys[i,b,j]=code
    np.testing.assert_equal(keys!='',h['index']>=0)
    np.testing.assert_allclose(score.sum(-1),(h['index']>=0).astype(float),atol=1.e-8)
    assert score.shape[-1]==2*len(SPEC[t]['classes'])+2
    return dict(key=keys,rating=score,match=h['index'],stamp=h['clock'],source=h['source'],
           fresh=changed,paid=h['query']!='')


@lru_cache(14)
def all_readings(t,s):
    h=receipts(t,s);g=scores(s);p=g.parent/(t+'.json')
    k=read(g);d=read(p)
    assert d['cfg']==k['cfg']==spec(s,TEST)and k['files'][t]==sha(p)
    assert digest([d['claims'],d['scores']])==d['sha']
    np.testing.assert_equal(d['ids'],h['ids'])
    return reshape(t,before(t,s),h,d)


def evidence(t,k):
    return take(all_readings(t,part(k)),offset(t,k))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('inspect','read'))
    p.add_argument('stage',choices=PHASES)
    p.add_argument('--physical',type=int,choices=[0,1])
    r=p.parse_args()
    assert (r.physical is not None)==(r.action=='read')
    args=SimpleNamespace(physical=r.physical,inspect=r.action=='inspect')
    value_bench.run(args,[r.stage],[TEST],READER,spec,deliveries)

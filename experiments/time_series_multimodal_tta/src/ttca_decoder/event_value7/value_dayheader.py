"""Reread the identical agency and title at the identical hour without returning any body or its scores."""
from value_daytrade import (np,Path,sha,read,digest,info,ArgumentParser,apply,profile,ratings_,
      authorized,reserved,LOCKED,CLOSE,FINAL,FULL,BROAD,PEER,AUTOALL,IMPOSE,mark_,judge_spec,judge_root,
      trace,request_spec,OPTIONS,index,edition,value_bench)
from types import SimpleNamespace
import value_daytrade

FLAT=value_bench.FLAT
SOURCES=(FULL,PEER,BROAD,IMPOSE,AUTOALL)
EMPTY={key+'_title':key for key in SOURCES}


def file(s):return value_bench.key_(judge_root(LOCKED),s,FLAT)


def header(j):
    g=index();i=int(g['owner'][j])
    return dict(ts=int(g['issued'][i]),issuer=str(g['sender'][i]),headline=edition(i)[0])


def select(t,s):
    z=info(t,s)
    book=reserved(t,s,z)
    return authorized({k:book[k]for k in SOURCES},len(z['ids']))


def examples(t,s):
    z=info(t,s);items=[]
    h=trace(LOCKED,t,s,request_spec)
    np.testing.assert_equal(h['ids'],z['ids'])
    chosen=select(t,s)
    assert np.all((h['requests'][chosen]!=''))
    for i,uid in enumerate(z['ids']):
        docs={OPTIONS[j]:header(int(h['match'][i,j]))for j in np.flatnonzero(chosen[i])if h['match'][i,j]>=0}
        assert all(set(x)=={'ts','issuer','headline'}for x in docs.values())
        items.append(dict(id=str(uid),cut=int(z['times'][i]),start=int(z['start'][i]),end=int(z['end'][i]),docs=docs))
    return items


def setup(s,k):
    assert k==FLAT
    return judge_spec(LOCKED,s)|dict(kind=k,compiler=sha(Path(__file__)),orders=sha(mark_(s)),
        source=list(SOURCES),parent=sha(Path(value_daytrade.__file__)),sequence=0)


def controls(t,s,h):
    f=file(s);v=read(f);p=f.parent/(t+'.json')
    r=read(p)
    assert v['cfg']==r['cfg']==setup(s,FLAT)and v['files'][t]==sha(p)
    assert r['sha']==digest([r['claims'],r['scores']])
    np.testing.assert_equal(r['ids'],info(t,s)['ids'])
    scores=np.zeros_like(h['rating']);tokens=np.full_like(h['key'],'')
    for i,row in enumerate(r['claims']):
        for key,k in row.items():
            j=OPTIONS.index(key)
            scores[i,j]=r['scores'][k];tokens[i,j]=k
    expected=select(t,s)&(h['match']>=0)
    np.testing.assert_equal(tokens!='',expected)
    np.testing.assert_allclose(scores.sum(-1),expected.astype(float),atol=1.e-8)
    return h|dict(key=tokens,rating=scores,match=np.where(expected,h['match'],-1))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(CLOSE,FINAL))
    p.add_argument('action',choices=('inspect','read'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    assert a.action=='inspect'or a.physical in (0,1)
    args=SimpleNamespace(physical=a.physical,inspect=a.action=='inspect')
    value_bench.run(args,[a.stage],[FLAT],judge_root(LOCKED),setup,examples)

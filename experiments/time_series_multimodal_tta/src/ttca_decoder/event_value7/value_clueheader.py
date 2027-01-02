"""Reread only the issued headline for the learned question. Keep numerical verification unchanged."""
from value_cluestory import (np,Path,sha,digest,read,ArgumentParser,SimpleNamespace,value_bench,SPEC,info,
        data,assemble,score,reader,reading,LATER,offset,TEST)
from value_cluetrial import ACTUAL,BOTH,tag,STUDY,config,ARMS_TEXT
from value_clueactions import prior,fit,apply,UNION,take,VALID,CHECK
import value_cluetrial,value_cluestory

LABEL=tag(ACTUAL,BOTH)
FLAT=value_bench.FLAT


def masked(h):
    assert tuple(h['actions'])==ARMS_TEXT
    return np.broadcast_to(np.asarray(ARMS_TEXT)==LABEL,h['take'].shape)


def examples(t,s):
    assert s==LATER
    h=data(STUDY,s,t,config)
    docs=assemble(info(t,s),h,masked(h),False)
    assert all(set(a)=={'issuer','headline','ts'}for r in docs for a in r['docs'].values())
    return docs


def spec(s,v):
    assert s==LATER and v==FLAT
    return reading(STUDY,s,v)|dict(version=v,author=LABEL,implementation=sha(Path(__file__)),
                source=sha(Path(value_cluetrial.__file__)))


def file():return score(STUDY,LATER,FLAT)


def control(t):
    h=data(STUDY,LATER,t,config)
    g=file();f=g.parent/(t+'.json');a=read(g);b=read(f)
    assert a['cfg']==b['cfg']==spec(LATER,FLAT)and sha(f)==a['files'][t]
    assert b['sha']==digest([b['claims'],b['scores']])
    np.testing.assert_equal(h['ids'],b['ids'])
    j=ARMS_TEXT.index(LABEL)
    answer=h['take'][:,j:j+1]
    z=np.zeros((len(answer),1,len(SPEC[t]['classes'])*2+2))
    keys=np.full((len(answer),1),'',dtype='U64')
    for i,m in enumerate(b['claims']):
        assert set(m)<={LABEL}
        if LABEL in m:
            keys[i,0]=m[LABEL]
            z[i,0]=b['scores'][m[LABEL]]
    np.testing.assert_equal(answer>=0,keys!='')
    np.testing.assert_allclose(z.sum(-1),(answer>=0).astype(float),atol=1.e-8)
    return dict(stamp=h['when'][:,j:j+1],rating=z,key=keys)


def changes(t,k):
    assert k in (VALID,CHECK)
    a=take(control(t),offset(t,k))
    return apply(prior(t,k),a,fit(t,k,UNION))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('inspect','read'))
    p.add_argument('--physical',type=int,choices=(0,1))
    r=p.parse_args()
    assert (r.physical is not None)==(r.action=='read')
    args=SimpleNamespace(physical=r.physical,inspect=r.action=='inspect')
    value_bench.run(args,[LATER],[FLAT],reader(STUDY),spec,examples)

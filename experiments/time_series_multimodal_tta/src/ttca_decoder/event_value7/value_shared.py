"""A single fit per observed publisher: identical visible articles now have the same prediction for any wording."""
from value_lens import (BASE,SEED,SEEDS,TASKS,OUT,STAGES,Path,sha,digest,lru_cache,Counter,defaultdict,np,
        store,read,publish,utc,ArgumentParser,obtain,solve_pair,MARGINAL,MIN,at,
        monotonic,examples)
from unittest.mock import patch
import value_lens as source

DIR=BASE/'shared_reader'
SELECT='one most recent recorded publication per issuer and settled decision, then stable hash'


def history(rows,issuer):
    # History only. A report fetched through 40 near-synonyms contributes one observation, not 40.
    seen=set()
    i=[];j=[]
    for a,line in enumerate(rows['publisher']):
        choices=np.flatnonzero((line==issuer)&(rows['doc'][a]!=''))
        if not len(choices):continue
        by_body={}
        for b in choices:
            key=rows['passage'][a,b]
            if key in seen:continue
            if key not in by_body or rows['time'][a,b]>rows['time'][a,by_body[key]]:by_body[key]=b
        if not by_body:continue
        content=min(by_body,key=lambda k:(-rows['time'][a,by_body[k]],k))
        i.append(a);j.append(by_body[content]);seen.add(content)
    return np.asarray(i,int),np.asarray(j,int)


def positions(rows,issuer):
    # Batching the same input is only a cache optimization. No current candidate contributes a feature to another.
    group=defaultdict(list)
    for i,j in zip(*np.nonzero((rows['publisher']==issuer)&(rows['doc']!=''))):
        group[i,rows['time'][i,j],rows['full'][i,j],rows['title'][i,j]].append(j)
    return group


def compute(t,stage,lookup):
    old,now=examples(t,stage)
    n,m=now['full'].shape
    output={k:np.zeros((n,m,now['p'].shape[-1]))for k in MARGINAL}
    valid=np.zeros((n,m),bool)
    repeated=np.zeros_like(valid)
    rows=[]
    # Use a single anonymous null name only if the publication contains no issuer.
    for publisher in sorted(set(now['publisher'][now['doc']!=''])):
        i,j=history(old,publisher)
        same=positions(now,publisher)
        a,b=map(np.asarray,zip(*[(r[0],js[0])for r,js in same.items()]))
        active=len(i)>=MIN
        prior=set(old['passage'][i,j])
        assert len(i)==len(prior)==len(set(i))
        keep=np.array([v in prior for v in now['passage'][a,b]])
        rows.append(dict(task=t,arm=publisher,history=len(i),current=len(a),repeated=int(keep.sum()),
                       scored=len(a)if active else 0,queries=sum(map(len,same.values()))))
        if not active:continue
        train=at(old,i,j);test=at(now,a,b)
        values=solve_pair(train,test,old['y'][i],lookup)
        for v,(idx,js)in enumerate(same.items()):
            loc=idx[0]
            valid[loc,js]=True
            repeated[loc,js]=keep[v]
            for k,p in values.items():output[k][loc,js]=p[v]
    for value in output.values():
        np.testing.assert_allclose(value.sum(-1),valid,atol=1.e-8)
        assert np.min(value)>=0.
    return dict(ids=now['ids'],eligible=valid,repeated=repeated,**output),rows,int(old['settle'].max()),int(now['clock'].min())


def stamp(stage):return DIR/stage/'complete.json'


def spec(stage):
    return dict(source=source.settings(stage),program=sha(Path(__file__)),history=SELECT)


def run(stages):
    with patch.multiple(source,stamp=stamp,compute=compute):
        # The upstream loader also checks the inputs and code of this exact grouping rule.
        orig=source.settings
        def info(stage):
            return dict(source=orig(stage),program=sha(Path(__file__)),history=SELECT)
        source.scores.cache_clear()
        try:
            with patch.object(source,'settings',info):source.build(stages)
        finally:source.scores.cache_clear()


@lru_cache(21)
def scores(t,stage):
    f=stamp(stage)
    loc=f.parent/(t+'.npz')
    log=loc.with_suffix('.json')
    r=read(f)
    assert r['spec']==spec(stage) and sha(log)==r['tasks'][t] and sha(loc)==read(log)['sha']
    with np.load(loc,allow_pickle=False)as d:b=dict(d)
    z,a,defs=obtain(t,stage)
    np.testing.assert_array_equal(b['ids'],z['ids'])
    return z,a,defs,b


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',choices=STAGES,nargs='+')
    run(p.parse_args().stages)

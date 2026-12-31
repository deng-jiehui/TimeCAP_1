"""Assemble one immutable label-free panel for any new query bundle on the dated catalogue."""
from value_data import (OUT,CACHE,TASKS,SEEDS,np,sha,read,Path,save_npz,publish,table,digest,utc,
                         monotonic,ArgumentParser,lru_cache)
from value_dense import BASE,ROOT,evidence,leads,output,results,catalogue,verify
from value_panel import marker,batch,check_arrays,assemble,DB
from value_trees import project
from value_actions import config,DIR
from unittest.mock import patch
from contextlib import closing
import value_panel
import sqlite3

SHARED=('p','pred','off','slope','ix','times','start','end','dates','ids')


def mark(stage,policy):return ROOT/'views'/stage/policy/'complete.json'


def source(stage,policy):
    return dict(reader=sha(evidence(stage,policy)),lookup=sha(output(stage,policy)),
             code=sha(Path(__file__)),base=sha(marker(stage)))


def view(stage,policy):
    flag=mark(stage,policy)
    spec=source(stage,policy)
    if flag.exists():
        assert read(flag)['spec']==spec
        for t in TASKS:projected(t,stage,policy)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    ev=read(evidence(stage,policy))
    assert ev['digest']==digest([ev['rows'],ev['raw']])
    assert ev['spec']['base']['lookup']==spec['lookup']
    a=catalogue()
    pairs=iter(zip(leads(stage,policy),results(stage,policy),ev['rows'],strict=True))
    files={};names=None
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        for t in TASKS:
            z=batch(t,stage)
            values={k:z[k]for k in SHARED}
            items=[]
            for uid in z['ids']:
                (key,args),instance,ident=next(pairs)
                assert uid==key==instance['id']==ident['id']
                if names is None:names=list(args)
                assert list(args)==names
                r=a['views'][uid]
                verify(r,a['docs'],instance,args)
                with patch.object(value_panel,'PROMPTS',names):
                    items.append(assemble(r,args,instance['hits'],ev,ident['keys'],a['docs'],db))
            for k in items[0]:values[k]=np.asarray([row[k]for row in items])
            check_arrays(values)
            files[t]=save_npz(flag.parent/(t+'.npz'),**values)
            print(utc(),stage,policy,t,len(items))
        assert next(pairs,None)is None
    publish(flag,dict(spec=spec,files=files,arms=names,utc=utc(),seconds=monotonic()-start))


@lru_cache(21)
def projected(t,stage,policy=BASE):
    mark_=mark(stage,policy)
    metadata=read(mark_)
    f=mark_.parent/(t+'.npz')
    assert sha(f)==metadata['files'][t] and metadata['spec']==source(stage,policy)
    with np.load(f,allow_pickle=False)as p:d=dict(p)
    check_arrays(d)
    return d


def unified(t,stage,policies):
    start=projected(t,stage)
    names=list(read(mark(stage,BASE))['arms'])
    data={**start}
    for p in policies:
        addon=projected(t,stage,p)
        for k in SHARED:np.testing.assert_array_equal(start[k],addon[k])
        for k in start:
            if k not in SHARED:data[k]=np.concatenate((data[k],addon[k]),axis=1)
        names.extend([p+'_'+key for key in read(mark(stage,p))['arms']])
    check_arrays(data)
    return data,names


def post(z,stage):
    # In a unified panel the first two columns are always the public controls used by the common gate.
    return project(z,DIR/stage,config(stage))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('fit','cal','review'))
    p.add_argument('--policy',default=BASE)
    args=p.parse_args()
    view(args.stage,args.policy)

"""Append new evidence families without fitting or regenerating any older question."""
from value_nearby import (LOCK,EMBED,STORE,REPORT,PRICE,additions,literal,sha,digest,read,publish,np,
           monotonic,Counter,Path,lru_cache,ArgumentParser,patch,SEED,OUT,utc)
from value_twins import (model,load,histories,signature,TASKS,PARTS,save_npz,batch,source_free,BASE)
from value_extract import directory
from value_questionset import (cards,plan,run,settings,candidates,LOCKED)
from contextlib import contextmanager
from value_data import targets,data
import value_questionset as prompts
import value_twins

PROPOSALS=STORE/'questions.json'
MORE=(REPORT,PRICE)


@lru_cache(1)
def book():
    news=additions()
    facts={}
    for key,d in news['docs'].items():
        assert d['channel']in MORE and d['uid']==key
        facts[digest([key,d['content']])]=dict(kind=d['channel'],key=key,time=d['ts'],passage=d['content'],
                        fields=literal(d),issuer=d['issuer'],title=d['title'],source=d['stream'])
    out={}
    for uid,items in news['items'].items():
        row={}
        for key in items:
            d=news['docs'][key]
            assert d['channel'] not in row
            row[d['channel']]=[digest([key,d['content']])]
        out[uid]=row
    return dict(index=out,facts=facts)


@lru_cache(1)
def combined():
    previous=directory();more=book()
    assert not set(previous['facts'])&set(more['facts'])
    assert set(previous['index'])==set(more['index'])
    out={}
    for uid,a in previous['index'].items():
        b=more['index'][uid]
        assert not set(a)&set(b)
        out[uid]={**a,**b}
    return dict(index=out,facts={**previous['facts'],**more['facts']})


@contextmanager
def separate():
    # The prior reader and all its lru caches refer to the original catalogue.
    load.cache_clear()
    try:
        with patch.object(value_twins,'directory',book),patch.object(prompts,'directory',book):
            yield
    finally:load.cache_clear()


def instructions():
    return dict(base=settings(),additional=sha(LOCK),script=sha(Path(__file__)),old=sha(LOCKED))


def propose(physical):
    with separate(),patch.multiple(prompts,LOCKED=PROPOSALS,settings=instructions):
        # The parent checks the physical UUID and the RTX 3090 mapping 0/1 -> logical 2/3 before loading.
        run(physical)


@lru_cache(7)
def options(t):
    data_=read(PROPOSALS)
    assert data_['spec']==instructions() and data_['digest']==digest(data_['rows'])
    new=[d for d in data_['rows']if d['task']==t]
    assert all(d['kind']in MORE and d['until']<d['cut']for d in new)
    return candidates(t)+new


def receipt(stage):return STORE/'training'/stage/'complete.json'


def contract(stage):return dict(definition=sha(Path(__file__)),source=sha(LOCK),prior=signature(stage))


def train(stage):
    tic=monotonic()
    dest=receipt(stage)
    cfg=contract(stage)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    result={}
    with separate():
        for t in TASKS:
            models={}
            history=histories(t,stage)
            for key,items in load(t,stage).items():
                if not history.get(key):continue
                v=model(t,stage,key,history[key],items)
                if not v:continue
                values,info=v
                f=dest.parent/t/(digest(key)[:16]+'.npz')
                if f.exists():
                    with np.load(f,allow_pickle=False)as old:
                        for k,z in values.items():np.testing.assert_array_equal(old[k],z)
                    stamp=sha(f)
                else:stamp=save_npz(f,**values)
                models[key]=dict(info,path=f.name,sha=stamp)
            print(utc(),t,list(models))
            result[t]=models
    publish(dest,dict(spec=cfg,tasks=result,utc=utc(),seconds=monotonic()-tic))


@lru_cache(22)
def readers(t,stage):
    f=receipt(stage)
    group=read(f)
    assert group['spec']==contract(stage)
    z=source_free(t,stage,BASE)
    heads=dict(value_twins.readings(t,stage))
    for name,desc in group['tasks'][t].items():
        assert name not in heads
        p=f.parent/t/desc['path']
        assert desc['sha']==sha(p)and desc['latest']<z['times'].min()
        with np.load(p,allow_pickle=False)as u:d=dict(u)
        np.testing.assert_array_equal(d['ids'],z['ids'][d['i']])
        assert np.all(d['when']<z['times'][d['i']])
        heads[name]=d
    return heads


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=(*PARTS,'questions'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.mode=='questions':propose(a.physical)
    else:train(a.mode)

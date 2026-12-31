"""Normalize proposal comparisons to the identical pre-search question. No outcome reads."""
from value_data import (OUT,CACHE,SEED,PARTS,TASKS,targets,data,publish,digest,Path,sha,old,
              lru_cache,ArgumentParser,Counter,read,utc,monotonic)
import value_writer as writer
from unittest.mock import patch

DIR=OUT/'proposals'
HIDDEN=CACHE/'choice'
ROLES=('initial','different','stay')


@lru_cache(None)
def examples(stage):
    bank={}
    mapping=[]
    previous=[writer.rows(stage,tag) for tag in writer.TAGS]
    with patch.object(writer.w,'state',writer.state):
        for j,(t,i) in enumerate(targets(stage)):
            src=data(t)
            base=writer.w.prompt(t,stage,i)
            texts=[a[j]['raw'] for a in previous]+['STOP']
            keys=[digest([base,x])for x in texts]
            for k,x in zip(keys,texts,strict=True):
                assert bank.setdefault(k,(base,x))==(base,x)
            assert all(a[j]['id']==str(src['ids'][i]) for a in previous)
            mapping.append(dict(t=t,i=i,id=str(src['ids'][i]),keys=keys,cut=int(src['times'][i]),
                             end=int(src['end'][i])))
    return bank,mapping


@lru_cache(None)
def earlier():
    import torch
    known={}
    for part in old.PARTS:
        rec=read(old.OUT/'features'/(part+'.json'))
        for name,value in rec['spec']['files'].items():
            p=old.CACHE/'inputs'/part/name
            assert sha(p)==value
            items=torch.load(p,map_location='cpu',weights_only=True)
            for h in items:
                assert len(h)==64
                known[h]=p
    return known


def check(stage):
    start=monotonic()
    jobs,group=examples(stage)
    info=dict(stage=stage,questions=len(group),pairs=sum(r['keys'][0]!=r['keys'][1] for r in group),
              jobs=len(jobs),reusable=sum(h in earlier()for h in jobs),inputs=digest(list(jobs)))
    print({k:v for k,v in info.items()if k!='inputs'})
    note=DIR/'verified'/(stage+'.json')
    if note.exists():assert read(note)['data']==info
    else:publish(note,dict(data=info,code=sha(Path(__file__)),seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    for stage in PARTS:check(stage)

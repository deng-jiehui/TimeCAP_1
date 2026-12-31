"""Additional attribution: apply the same learned low-rank weights during free query generation."""
from replay_data import (Path,OUT,CACHE,FROZEN,SEEDS,SEED,TASKS,HERE,Model,hardware,
        ArgumentParser,read,sha,utc,digest,publish,ready,each,data,monotonic,Counter,LOCK_EX,LOCK_NB,flock)
from replay_plan import PLAN,MAIN,INIT,AUTOMATIC,TARGET,BASE,contract,earlier,key,histories
from replay_writer import prompt,decode,DATE,rows
from replay_lora import verified,MODEL_MARK,model_path,load_adapter
from query_lora import intercept
from unittest.mock import patch

S='replay'
FRESH='generate'
HEAD='generate_title'
CONSTANT='generate_fixed'
ADDED=(FRESH,HEAD,CONSTANT)
COMPARISONS=((FRESH,BASE),(FRESH,AUTOMATIC),(FRESH,TARGET),(FRESH,INIT),(FRESH,MAIN),(FRESH,HEAD))
OTHER_PAIRS=((CONSTANT,'agent_fixed'),(CONSTANT,'auto_fixed'),(CONSTANT,BASE))
EXTRA=OUT/'generation'
DESIGN=EXTRA/'plan.json'
QUERIES=EXTRA/'written.json'
EXTRA_FREEZE=EXTRA/'frozen.json'
ENTRY=sha(Path(__file__))


def protocol():
    return dict(parent=sha(PLAN),program=ENTRY,seeds=SEEDS,stage=S,arms=ADDED,comparisons=COMPARISONS,
        secondary=OTHER_PAIRS,base='Same training rewards, same three earlier-only trained adapters as choice. '
         'At deployment generate one new free text request with the updated model, without seeing either frozen '
         'proposal. No auto delegation. Read the shared one-hit budget, exact same reader. Shared strength '
         'from main calibration, and a separate prior fixed 1/4 diagnostic. No optimization or own calibration. '
         'Heading control retains issuer and timestamp. Reuse all prompt matches. Reused original training segment only. '
         'All generator parameters must predate the first cutoff in the respective task. '
         'No answer access before the primary and extra freezes. Supplement does not displace the primary method.')


def plan():
    contract()
    if not DESIGN.exists():
        assert not FROZEN.exists() and not MODEL_MARK.exists()
        publish(DESIGN,dict(spec=protocol(),utc=utc()))
    assert digest(read(DESIGN)['spec'])==digest(protocol())
    return sha(DESIGN)


def path(h,seed):
    return EXTRA/'queries'/(h+'_'+str(seed)+'.json')


def metadata(h,seed):
    p=model_path(h,MAIN,seed)
    info=read(p.with_suffix('.json'))
    assert sha(p)==info['weights']
    return dict(program=ENTRY,model=info['weights'],plan=plan(),training=sha(MODEL_MARK),
                history=h,seed=seed,latest=info['latest'])


def visits(h):
    return [(t,i) for t,i in each(S) if key(earlier(t,S))==h]


def decode_one(llm,h,seed):
    spec=metadata(h,seed)
    dest=path(h,seed)
    if ready(dest,spec):
        return
    started=monotonic()
    points=visits(h)
    jobs=[(prompt(t,S,i),0) for t,i in points]
    assert min(int(data(t,S)['times'][i])for t,i in points)>spec['latest']
    adapter=load_adapter(llm.model,model_path(h,MAIN,seed)).eval()
    def adapter_id(q,n):
        return digest([spec['model'],Model.key(q,n)])
    with intercept(llm.model,adapter),patch.object(llm,'key',adapter_id):
        replies=llm.run('free '+h+' '+str(seed),jobs)
    result=[]
    for (t,i),(k,txt),(msg,n) in zip(points,replies,jobs,strict=True):
        assert k==adapter_id(msg,n)
        z=data(t,S)
        status,q=decode(txt)
        result.append(dict(t=t,i=i,id=str(z['ids'][i]),cut=int(z['times'][i]),key=k,raw=txt,
                           query=q,status=status,words=len(q.split()),date=bool(DATE.search(txt))))
    counts=dict(Counter(r['status']for r in result))
    publish(dest,dict(spec=spec,rows=result,counts=counts,gpu=llm.device,
            seconds=monotonic()-started,utc=utc()))
    print(utc(),seed,h,counts,flush=True)


def generate(physical,seeds):
    assert not EXTRA_FREEZE.exists()
    plan()
    verified()
    cache=CACHE/'direct'
    cache.mkdir(exist_ok=True,parents=True)
    with (cache/('writer_'+str(physical)+'.lock')).open('a+') as g:
        flock(g,LOCK_EX|LOCK_NB)
        todo=[(h,seed) for seed in seeds for h in histories() if not ready(path(h,seed),metadata(h,seed))]
        if not todo:
            print('all requested samples are present')
            return
        # ustc physical RTX 3090 0/1 map to CUDA 2/3. The shared loader checks UUID and idle state.
        hardware(physical)
        llm=Model(cache/('writer_'+str(physical)+'.sqlite'),physical)
        llm.model.requires_grad_(False)
        try:
            for h,seed in todo:
                with (cache/(h+'_'+str(seed)+'.lock')).open('a+') as lock:
                    flock(lock,LOCK_EX|LOCK_NB)
                    decode_one(llm,h,seed)
        finally:
            llm.close()


def merge():
    verified()
    files={}
    records={}
    for seed in SEEDS:
        for h in histories():
            file=path(h,seed)
            cfg=metadata(h,seed)
            assert ready(file,cfg)
            files[file.name]=sha(file)
            for (t,i),r in zip(visits(h),read(file)['rows'],strict=True):
                assert (r['t'],r['i'],r['cut'])==(t,i,int(data(t,S)['times'][i]))
                assert r['key']==digest([cfg['model'],Model.key(prompt(t,S,i),0)])
                assert r['cut']>cfg['latest'] and decode(r['raw'])==(r['status'],r['query'])
                assert (seed,t,i)not in records
                records[seed,t,i]=r
    origins=[dict(id=str(data(t,S)['ids'][i]),t=t,i=i,questions=[records[seed,t,i] for seed in SEEDS])
                for t,i in each(S)]
    assert len(origins)==1067 and all(r['id']==item['id']for item in origins for r in item['questions'])
    cfg=dict(weights=sha(MODEL_MARK),sets=files,plan=plan())
    if not ready(QUERIES,cfg):
        assert not EXTRA_FREEZE.exists()
        publish(QUERIES,dict(spec=cfg,rows=origins,utc=utc()))
    assert origins==read(QUERIES)['rows']
    print(len(records),'verified direct free questions')
    return origins


if __name__=='__main__':
    c=ArgumentParser()
    c.add_argument('action',choices=['register','generate','merge'])
    c.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    c.add_argument('--physical',type=int,choices=[0,1])
    opt=c.parse_args()
    if opt.action=='register':
        print(plan())
    elif opt.action=='merge':
        merge()
    else:
        assert opt.physical is not None
        generate(opt.physical,opt.seeds)

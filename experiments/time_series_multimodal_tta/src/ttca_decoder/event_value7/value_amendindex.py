"""Append only new requests. Older material, inference and forward rewards remain frozen."""
from value_amend import (ROOT,REGISTER,EVENT,RESPONSE,REAL,PLACEBO,BLIND,ASSOC,TARGET,STAT,ORIGINAL,
     EDITS,ALL as MODES,ASK,edited,cases,TRAIN,CLOSE,PHASES,T1,SOURCES)
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote)
from value_lexfetch import (retrieve as inventory,phase as acquired,address,parent,SLICES,STAGES,
                            check_result,from_cache,fingerprint)
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_topicviews import (PLAIN,zeros,open_terms,DESK,CROWD,DIGITS,USUAL,LEN)
from value_assimilate import state,history,posterior
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate
from value_reachability import band,possible
from value_firmness import origin,PRIOR,PRIMARY
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_purchases import plans as priced,DYNAMIC,ENOUGH,post_value,act,weights
from value_lexbid import (TRIAL as BASELINE,MAIN,BRIDGE,LEXICAL,truncate,billed,matched,restricted,service_count)
from value_backcast import delivery,absent,moved
from contextlib import ExitStack
from unittest.mock import patch
import value_lexbid,value_lexprice,value_lexfetch,value_amend,value_topicviews,value_actionloss

STORE=ROOT/'receipts'
RECORD=ROOT/'fit'
DONE=RECORD/'complete.json'


def structure(legacy,rows):
    order={address(a):int(a['index'])for a in legacy}
    assert list(order.values())==list(range(len(legacy)))
    parent=len(legacy)
    mapping={mode:list(range(parent))for mode in MODES}
    for i,opts in rows.items():
        j=int(i);base=legacy[j]
        assert base['side']==PLAIN and base['channel']in SOURCES
        for mode in MODES:
            a=opts[mode]
            if a['status']!=ASK:continue
            q=base['channel'],tuple(a['terms']),PLAIN
            assert len(q[1])==len(base['words'])+1 and set(base['words'])<set(q[1])
            mapping[mode][j]=order.setdefault(q,len(order))
    return list(order),mapping,[]


def config(s):
    return dict(stage=s,requests=sha(REGISTER),prior=sha(acquired(s)),code=sha(Path(__file__)),
        seed=SEED,seeds=list(SEEDS),clock=sha(SETUP),hours=LEN//3600,cap=USUAL,
        dependencies=[sha(Path(m.__file__))for m in (value_amend,value_lexfetch,value_topicviews)])


def phase(s):return STORE/s/'complete.json'
def taskfile(t,s):return STORE/s/(t+'.json')


def fetch(s):
    cfg=config(s);start=monotonic();dest=phase(s)
    if dest.exists():assert read(dest)['spec']==cfg;return
    work=edited()
    ledger={};requested=0
    with open_terms()as(db,idx):
        for t in TASKS:
            names,_,_,x,_=inventory(t,s)
            # In-process adapter for the unchanged chunk writer. Only immutable input and
            # storage names vary. Keep the original cache and its signatures untouched.
            with patch.multiple(value_lexfetch,config=lambda stage:cfg,taskfile=taskfile,
                topics=lambda task,stage:({},names,x),
                structure=lambda task,initial:structure(initial,work[task])):
                requested+=value_lexfetch.recover(t,s,db,idx,ledger)
    publish(dest,dict(spec=cfg,tasks={t:sha(taskfile(t,s))for t in TASKS},new_requests=requested,
                 utc=utc(),seconds=monotonic()-start))
    print(utc(),s,'new',requested,round(monotonic()-start,2),flush=True)


@lru_cache(21)
def archive(t,s):
    note=read(phase(s));f=taskfile(t,s);d=read(f)
    assert note['spec']==config(s)==d['spec'] and note['tasks'][t]==sha(f)
    former,_,_,x,_=inventory(t,s)
    keys=former+d['additional'];parts=[x]
    assert d['original']==len(former)
    for i,h in enumerate(d['parts']):
        q=f.parent/t/(str(i*SLICES)+'.json');blob=q.with_suffix('.npz')
        assert h==sha(q)and read(q)['hash']==sha(blob)
        with np.load(blob,allow_pickle=False)as tmp:parts.append(dict(tmp))
    material={k:np.concatenate([v[k]for v in parts],axis=1)for k in zeros(1)}
    assert material['hit'].shape==(len(state(t,s)['ix']),len(keys))
    edit={m:np.array(v,int)for m,v in d['rows'].items()}
    return keys,edit,[],material,len(former)


def receipt():
    return dict(archive=sha(phase(TRAIN)),prices=sha(TRAINED),seed=SEED,seeds=list(SEEDS),
           stride=UNIT,code=sha(Path(__file__)),reader=sha(Path(value_actionloss.__file__)),
           forward=sha(Path(value_lexprice.__file__)))


def price():
    cfg=receipt();tic=monotonic()
    if DONE.exists():assert read(DONE)['spec']==cfg;return
    files={}
    for t in TASKS:
        path=RECORD/(t+'.json');blob=path.with_suffix('.npz')
        if not path.exists():
            if not blob.exists():
                with patch.object(value_lexprice,'purchased',archive):
                    data=value_lexprice.assist(t)
                save_npz(blob,**data)
            else:
                with np.load(blob,allow_pickle=False)as data:
                    assert set(data)==set(VARS)
                    assert data['brier'].shape==(len(ability(t)['example']),len(archive(t,TRAIN)[0])-archive(t,TRAIN)[4])
            with np.load(blob,allow_pickle=False)as data:n=list(data['brier'].shape)
            publish(path,dict(spec=cfg,sha=sha(blob),shape=n))
        a=read(path);assert a['spec']==cfg and a['sha']==sha(blob)
        files[t]=sha(path)
        print(utc(),t,a['shape'],round(monotonic()-tic,2),flush=True)
    publish(DONE,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def ledger(t):
    desc=read(DONE);f=RECORD/(t+'.json');blob=f.with_suffix('.npz')
    assert desc['spec']==receipt() and desc['files'][t]==sha(f) and read(f)['sha']==sha(blob)
    a=ability(t)
    with np.load(blob,allow_pickle=False)as temp:
        return a|{k:np.concatenate((a[k],temp[k]),axis=1)for k in VARS}


def prepare(t,s,z):
    old,reach=prior_data(t,s,z)
    keys,edit,_,_,offset=archive(t,s)
    original,targets,_,_,start=archive(t,TRAIN)
    assert offset==start==len(old['keys']) and [address(a)for a in keys]==[address(a)for a in original]
    for k in MODES:np.testing.assert_array_equal(targets[k],edit[k])
    h=ledger(t)
    assert h['settled'].max()<z['times'].min()
    if len(keys)>offset:
        lo,hi=band(h|dict(readings=h['readings'][:,offset:]),z['p'].mean(0))
        reach=np.hstack((reach,possible(z,lo,hi)))
    return old|dict(previous=old,keys=keys,memo=h,edit=edit,former=offset),reach


def observe(t,s,z,h):
    ref=prior_read(t,s,z,h['previous'])
    keys,_,_,d,k=archive(t,s)
    x=measure(d,keys)if keys else np.empty((len(z['ix']),0))
    history_=h['memo']
    m,a=infer(history_['pre'],history_['truth'],history_['readings'][:,k:],z['p'].mean(0),x[:,k:])
    changes=np.concatenate([ref['moves'],m],axis=1)
    active=np.concatenate([ref['active'],a],axis=1)
    assert not np.any(changes[~active])and not np.any(active&~d['hit'])
    return h|dict(evidence=d,x=x,moves=changes,active=active)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('action',choices=(*STAGES,'price'))
    mode=p.parse_args().action
    price()if mode=='price'else fetch(mode)

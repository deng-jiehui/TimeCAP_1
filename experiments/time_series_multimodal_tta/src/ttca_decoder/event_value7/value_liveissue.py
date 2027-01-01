"""Resolve editioned series at forecast cutoff, before ranking. Independent articles stay independent."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss

ROOT=OUT/'editions'
# Publication types from the upstream archive, not task IDs. Local Storm Reports, independent
# news releases and speeches must never be collapsed just because they have the same issuer.
SERIAL=('discussion','zone','HWO','taf','flu')
APPEND='latest'
COLUMNS=('hit','at','id','latest','raw','span','bill')


def edition(series,channel):
    return (str(series),str(channel)) if channel in SERIAL else None


def versions(d,rows,cut):
    keys={int(j):edition(d['publisher'][j],d['channel'][j]) for j in rows}
    assert all(0<int(d['time'][j])<cut for j in keys)
    latest={}
    for j,name in keys.items():
        if name is not None:latest[name]=max(latest.get(name,0),int(d['time'][j]))
    eligible=[];older=[]
    for j in rows:
        name=keys[j]
        if name is None or d['time'][j]==latest[name]:eligible.append(int(j))
        else:older.append(int(j))
    return eligible,older


def update(d,rows,clock):
    ptr=[0];items=[];expire=[]
    for i,cut in enumerate(clock):
        live,old=versions(d,rows[i],cut)
        items.extend(live);ptr.append(len(items))
        expire.append(set(old))
    return np.array(ptr,int),np.array(items,int),expire


def plan(t,s,keys,initial):
    d=press();start,source=subset(t,s);z=state(t,s)
    n=len(z['ix'])
    arr=[source[start[i]:start[i+1]]for i in range(n)]
    ptr,items,old=update(d,arr,z['times'])
    cols=np.array([j for j,k in enumerate(keys)if k['channel']==DESK],int)
    if not len(cols):return cols,dict(stale=np.empty((n,0),bool))
    impact=np.array([[int(m)in group for m in ix]for group,ix in zip(old,initial['id'][:,cols],strict=True)])
    fields={k:initial[k][:,cols].copy() for k in COLUMNS}
    seen=fields['hit'].copy()
    assert not (impact&~seen).any()
    fields['available']=np.broadcast_to(np.diff(ptr)[:,None],seen.shape).copy()
    # A previously winning document that is still live remains the maximizer, including tie order.
    # Other cases require scoring only the changed postings at that cutoff.
    for v in np.flatnonzero(impact.any(0)):
        j=int(cols[v]);key=keys[j];idx=np.flatnonzero(impact[:,v])
        if not key['words']:continue
        local=[items[ptr[i]:ptr[i+1]]for i in idx]
        ids=np.concatenate(local)
        offsets=np.cumsum([0]+list(map(len,local)))
        row=dict(ix=z['ix'][idx],times=z['times'][idx])
        with patch.multiple(value_topicviews,subset=lambda a,b:(offsets,ids),state=lambda a,b:row):
            obs=issued(t,s,key['words'],key['side'])
        check_result(obs,row)
        for k in COLUMNS:fields[k][idx,v]=obs[k]
        for l,i in enumerate(idx):
            assert obs['id'][l]<0 or int(obs['id'][l])in local[l]
    assert not np.any(~seen&fields['hit'])
    return cols,dict(stale=impact,**fields)


def config(s):
    return dict(stage=s,code=sha(Path(__file__)),data=sha(acquired(s)),serial=list(SERIAL),
        training=sha(TRAINED),clock=sha(SETUP),seed=SEED,seeds=list(SEEDS),stride=UNIT,
        engine=[sha(Path(m.__file__))for m in(value_lexfetch,value_lexprice,value_topicviews,value_actionloss)])


def path(s):return ROOT/s/'complete.json'


def fit(t,keys,d,offset,cols):
    active=np.flatnonzero(d['stale'].any(0))
    old=ability(t)
    output={k:old[k][:,cols].copy()for k in VARS}
    if not len(active):return output
    # Reuse old historical prices for columns in which no issue changed.
    def part(u,s):
        assert t==u and s==TRAIN
        sub={k:d[k][:,active]for k in COLUMNS}
        return [keys[cols[j]]for j in active],{},[],sub,0
    with patch.object(value_lexprice,'purchased',part):
        add=value_lexprice.assist(t)
    for k in VARS:output[k][:,active]=add[k]
    return output


def build(s):
    note=path(s);cfg=config(s);start=monotonic()
    if note.exists():assert read(note)['spec']==cfg;return
    files={}
    for t in TASKS:
        f=ROOT/s/(t+'.json');blob=f.with_suffix('.npz')
        if not f.exists():
            keys,_,_,d,k=inventory(t,s)
            cols,new=plan(t,s,keys,d)
            extra=fit(t,keys,new,k,cols)if s==TRAIN else {}
            save={**new,'columns':cols,**{'fit_'+k:x for k,x in extra.items()}}
            if blob.exists():
                with np.load(blob,allow_pickle=False)as temp:
                    for k,v in save.items():np.testing.assert_array_equal(v,temp[k])
            else:save_npz(blob,**save)
            stale=new['stale']
            publish(f,dict(spec=cfg,sha=sha(blob),columns=len(cols),changed=int(stale.sum()),
                 queries=int(stale.any(0).sum()),expired=int((stale&~new['hit']).sum())if len(cols)else 0))
        a=read(f);assert a['spec']==cfg and a['sha']==sha(blob)
        files[t]=sha(f)
        print(utc(),t,a['columns'],a['queries'],a['changed'],a['expired'],round(monotonic()-start,2),flush=True)
    publish(note,dict(spec=cfg,tasks=files,seconds=monotonic()-start,utc=utc()))


@lru_cache(21)
def load(t,s):
    f=ROOT/s/(t+'.json');blob=f.with_suffix('.npz')
    a=read(path(s));assert a['spec']==config(s)and a['tasks'][t]==sha(f)
    assert read(f)['sha']==sha(blob)
    with np.load(blob,allow_pickle=False)as src:return dict(src)


def combine(t,s):
    keys,grid,tags,material,_=inventory(t,s)
    add=load(t,s);cols=add['columns']
    data={k:material[k].copy()for k in material}
    if len(cols):
        for k in (*COLUMNS,'available'):data[k][:,cols]=add[k]
    age=np.zeros_like(material['hit']);age[:,cols]=add['stale']
    return keys,grid,tags,data,age


@lru_cache(7)
def ledger(t):
    src=load(t,TRAIN);cols=src['columns'];old=ability(t)
    new={k:v.copy()for k,v in old.items()}
    for k in VARS:new[k][:,cols]=src['fit_'+k]
    return new


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=STAGES)
    for stage in p.parse_args().stages:build(stage)

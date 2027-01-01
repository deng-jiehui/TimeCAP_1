"""Price the new retrieval against its own unconstrained parent, holding the prediction map fixed."""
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
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re
from value_demands import (BASE,HINTS,SUGGESTIONS,CASES,RANK,PERM,BLIND,COUNTS,RARE,COMMON,RESIDUAL,
    POLICIES,LEARNED,ACCEPT,bindings,hints)
from value_liveissue import update as active
from value_lexfetch import check_result,parent as billing
import value_demands,value_actionloss,value_assimilate
from value_requireindex import (index as stamp,load as material,postings)
from value_livebid import TRIAL as FIXED,GRANDFATHER,RESEARCH,SEEDLING,BASE as OTHER
from value_purchases import post_value,weights,ENOUGH
from value_actionloss import partitions
from value_backcast import moved
import value_requireindex,value_livebid

ROOT=BASE/'increment'
FIT=ROOT/'complete.json'
FIELDS=('delta','active','net','brier')


def pairs(route):
    return sorted({(i,int(j))for a in route.values()for i,j in enumerate(a)if j>=0 and i!=j})


def change_specs(t):
    keys,r,_,d,_=material(t,TRAIN);g=ability(t);z=state(t,TRAIN)
    before=g['readings'];anchors=pairs(r)
    left=np.array([x[0]for x in anchors],int)
    right=np.array([x[1]for x in anchors],int)
    x=measure(d,keys)if keys else np.empty((len(z['ix']),0))
    # The previous archive reader is fixed. The index supplying its observation can change.
    return anchors,x,left,right,z,g,before


def replay(t):
    lines,x,left,right,z,h,train=change_specs(t)
    y=np.full(len(x),-1,int);y[h['episodes']]=h['truth']
    p=z['p'].mean(0);n=h['example']
    orig=np.unique(left)
    columns=np.r_[orig,left]
    target=np.r_[orig,right]
    answer=x[n[:,None],target]
    mask=~np.isclose(answer,train[n[:,None],columns],rtol=0.,atol=0.,equal_nan=True)
    views={k:h[k][:,columns].copy()for k in FIELDS}
    # Forward shadow observations require new shifts only when the scalar actually changed.
    pos=0
    for earlier,now in partitions(z,h['episodes']):
        batch=np.arange(pos,pos+len(now));pos+=len(now)
        np.testing.assert_array_equal(n[batch],now)
        use=np.flatnonzero(mask[batch].any(0))
        if not len(use):continue
        move,active=infer(p[earlier],y[earlier],train[np.ix_(earlier,columns[use])],
                   p[now],x[np.ix_(now,target[use])])
        amount,net=evaluate(z,now,move,y)
        index=np.ix_(batch,use)
        for k,src in zip(FIELDS,(move,active,net,amount)):
            views[k][index]=src
    assert pos==len(n)
    comparison=np.searchsorted(orig,left)
    offset=np.arange(len(left))+len(orig)
    packet=dict(parent=left,child=right,scalar_changed=mask.sum(0))
    for k in FIELDS:
        packet['old_'+k]=views[k][:,comparison]
        packet['new_'+k]=views[k][:,offset]
    return packet


def settings():
    return dict(code=sha(Path(__file__)),old=sha(TRAINED),q=sha(stamp(TRAIN)),seeds=list(SEEDS),
             seed=SEED,block=UNIT,support=ENOUGH,algorithm=[sha(Path(m.__file__))for m in
             (value_livebid,value_actionloss,value_liveissue,value_requireindex)])


def run():
    cfg=settings();tic=monotonic()
    if FIT.exists():assert read(FIT)['spec']==cfg;return
    files={}
    for t in TASKS:
        f=ROOT/(t+'.json');p=f.with_suffix('.npz')
        if not f.exists():
            g=replay(t)
            if p.exists():
                with np.load(p,allow_pickle=False)as y:
                    for k,v in g.items():np.testing.assert_array_equal(y[k],v)
            else:save_npz(p,**g)
            publish(f,dict(spec=cfg,sha=sha(p),n=len(g['child']),
                       changed=int(g['scalar_changed'].sum())))
        a=read(f);assert a['spec']==cfg and a['sha']==sha(p);files[t]=sha(f)
        print(utc(),t,a['n'],a['changed'],round(monotonic()-tic,1),flush=True)
    publish(FIT,dict(spec=cfg,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def history_(t):
    a=read(FIT);f=ROOT/(t+'.json');p=f.with_suffix('.npz')
    assert a['spec']==settings()and a['files'][t]==sha(f)and read(f)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as x:return dict(x)


def earns(g,w):
    # The old unrestricted question and not searching are two distinct outside choices.
    # Both unconditional and prior-conditioned forecast gains must cover unanswered requests.
    b=g['new_brier'];n=g['new_net'];delta=b-g['old_brier'];diff=n-g['old_net']
    usable=g['new_active'].sum(0)>=ENOUGH
    result=np.broadcast_to(usable,(len(w),len(usable))).copy()
    for u in (w,np.ones_like(w)):
        result&=(u@b>EPSILON)&(u@n>=-EPSILON)&(u@delta>EPSILON)&(u@diff>=-EPSILON)
    return result


if __name__=='__main__':ArgumentParser().parse_args();run()

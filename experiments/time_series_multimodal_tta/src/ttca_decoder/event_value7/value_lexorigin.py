"""For frozen paired forecasts, distinguish new delivery, rereading, and protecting a prior."""
from value_data import (OUT,TASKS,SETUP,SEED,SEEDS,Path,sha,publish,table,read,utc,monotonic,np,
    vote,matrices,ArgumentParser,training)
from value_separation import (PRIMARY,CLOSE,snapshot,pick,origin,result,REPS,BLOCKS,evaluator,
    time_blocks,CLOCK,credit,identify,open_terms)
from value_forkaudit import tally
from value_lexbid import (TRIAL,MAIN,BRIDGE,GROUPS,PLAN,ZONE,purchased,search_done)
import value_lexbid,value_exposure,value_forkaudit,value_separation

REPORT=ZONE/'origin'
RELATIONS=dict(competition=(BRIDGE,MAIN),overall=(MAIN,PRIMARY))
FAMILY={}
for name,cells in GROUPS.items():
    a,b,c,d=[name+'_'+x for x in cells]
    for key,pairs in [('topic',[(c,a),(d,b)]),('language',[(b,a),(d,c)])]:
        head=name+'_'+key
        FAMILY[head]=[head+'_1',head+'_2']
        RELATIONS.update(dict(zip(FAMILY[head],pairs)))
VIEWS=('new_item','changed_decision','extra_request')
EFFECTS=('other','named','net')


def receipts(t,d,c,q):
    keys,_,_,material,_=purchased(t,CLOSE)
    h=dict(keys=keys,material=material,clock=d['times'])
    root=PLAN/CLOSE
    path=root/(t+'.npz')
    assert sha(path)==read(path.with_suffix('.json'))['data']
    cache={};details={}
    with np.load(path,allow_pickle=False)as ledger:
        for key in sorted({x for pair in RELATIONS.values()for x in pair}):
            details[key]=[None]*len(d['ix'])
            if key==PRIMARY:continue
            selection=ledger['ordered_'+key];amount=ledger['used_'+key]
            item=pick(d,key)
            np.testing.assert_array_equal(item['request'][0],selection)
            np.testing.assert_array_equal(item['observed'][0],amount>0)
            for i in np.flatnonzero(amount>0):
                j=int(selection[i]);n=int(amount[i]);ident=int(i),j,n
                if ident not in cache:cache[ident]=identify(c,q,h,i,j,n)
                details[key][i]=cache[ident]
    return details,keys


def separate(x,y,mask):
    return np.stack((x,y,np.where(mask,x,y),np.where(mask,y,x)))


def bundle(t,c,q):
    d=result(TRIAL,t,CLOSE)
    details,keys=receipts(t,d,c,q)
    base=pick(d,PRIMARY)
    k=base['p'].shape[-1];y=training(t)[d['ix']]
    comparisons=[];log=[];stats=[]
    for test,(a,b) in RELATIONS.items():
        x=pick(d,a);u=pick(d,b)
        fresh=np.array([m!=n for m,n in zip(details[a],details[b])])
        extra=x['asked'][0]&~u['asked'][0]
        if test not in ('competition','overall'):
            np.testing.assert_array_equal(x['asked'],u['asked'])
            np.testing.assert_array_equal(x['observed'],u['observed'])
        for label,mask in zip(VIEWS,(fresh,x['pred']!=base['pred'],extra)):
            comparisons.append(separate(x['pred'],u['pred'],mask))
        v,m,n=[vote(row['pred'],k)for row in (base,x,u)]
        tally_=tally(m,n,v,y)
        same=x['request'][0]==u['request'][0]
        stats.append(dict(task=t,contrast=test,assigned=len(v),extra=int(extra.sum()),
                   differing=int((~same).sum()),different_record=int(fresh.sum()),
                   same_record_new_question=int(((~same)&~fresh&x['observed'][0]).sum()),**tally_))
        for i in np.flatnonzero((x['pred']!=u['pred']).any(0)):
            def word(j):return 'none'if j<0 else repr(keys[j]['words'])
            log.append(dict(task=t,contrast=test,day=str(d['dates'][i]),id=str(d['ids'][i]),
                     y=int(y[i]),prior=int(v[i]),left=int(m[i]),right=int(n[i]),fresh=int(fresh[i]),
                     extra=int(extra[i]),left_q=word(x['request'][0,i]),
                     right_q=word(u['request'][0,i])))
    return dict(y=y,k=k,dates=d['dates'].tolist(),p=np.stack(comparisons)),stats,log


def measures(d,w):
    arr=d['p'];m,arms,r,n=arr.shape
    unique,codes=np.unique(arr.reshape(-1,n),axis=0,return_inverse=True)
    s=matrices(d['y'],unique,d['k'],w)[:,:,0]
    scores=s[:,codes.reshape(-1)].reshape(len(w),m,arms,r).mean(-1)
    out={}
    for j,name in enumerate(RELATIONS):
        out[name]=np.stack([credit(scores[:,j*len(VIEWS)+i]) for i in range(len(VIEWS))],axis=1)
    for name,(a,b) in FAMILY.items():out[name]=.5*(out[a]+out[b])
    return out


def report(by_task,block):
    rows=[]
    targets=['overall','competition',*FAMILY]
    for name in targets:
        aggregate=np.mean([p[name]for p in by_task.values()],axis=0)
        for t in (*TASKS,'equal7'):
            u=aggregate if t=='equal7'else by_task[t][name]
            for j,kind in enumerate(VIEWS):
                for i,key in enumerate(EFFECTS):
                    v=u[:,j,i];lo,hi,_=evaluator.bounds(v)
                    a,b,_=evaluator.bounds(v,len(targets)*len(VIEWS)*len(EFFECTS))
                    rows.append(dict(task=t,contrast=name,block=block,view=kind,component=key,
                              change=float(v[0]),lo=lo,hi=hi,adjusted_lo=a,adjusted_hi=b))
        if block==BLOCKS[0]:
            print(name,'net',round(aggregate[0,0,2]*100,4),
                    *np.round(aggregate[0,:,1]*100,4),flush=True)
    return rows


def run():
    flag=REPORT/'complete.json';tic=monotonic()
    cfg=dict(algorithm=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),input=sha(search_done(CLOSE)),
         actions=sha(PLAN/CLOSE/'complete.json'),setup=sha(SETUP),predictions=sha(snapshot(TRIAL,CLOSE)),
         reps=REPS,lengths=list(BLOCKS),code=[sha(Path(m.__file__))for m in
             (value_lexbid,value_exposure,value_forkaudit,value_separation)])
    if flag.exists():assert read(flag)['spec']==cfg;return
    data={};cases=[];counts=[];split=[]
    with open_terms()as(c,q):
        for t in TASKS:
            data[t],a,b=bundle(t,c,q)
            counts+=a;cases+=b
    for length in BLOCKS:
        w=time_blocks({t:q['dates']for t,q in data.items()},CLOCK,length,REPS)
        split+=report({t:measures(z,w[t])for t,z in data.items()},length)
    publish(flag,dict(spec=cfg,scores=table(REPORT/'credit.csv',split),
         counts=table(REPORT/'counts.csv',counts),cases=table(REPORT/'decisions.csv',cases),
         seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    ArgumentParser().parse_args();run()

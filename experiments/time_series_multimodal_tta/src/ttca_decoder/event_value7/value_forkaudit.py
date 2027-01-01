"""Attribute the matched advantage to retaining an incumbent versus changing its class.

This is an outcome-free partition of frozen *decisions*, not a new selectable policy.
Each training seed has its own partition. Majority counts are computed separately.
"""
from value_data import (OUT,TASKS,SETUP,SEED,SEEDS,Path,sha,publish,table,read,utc,monotonic,np,
    vote,matrices,ArgumentParser,training)
from value_separation import (DIRECT_EFFECTS,WITNESSES,PAIR,PRIMARY,CLOSE,snapshot,pick,
    origin,result,REPS,BLOCKS,evaluator,time_blocks,CLOCK,credit as allocate)
import value_separation,value_pairs

STORAGE=OUT/'diagnosis'/'retention'
LABEL='adaptive_vs_conditional'
CASES=(LABEL,'trained_vs_plain','always_vs_topic','adaptive_vs_topic','trained_rewrite','plain_rewrite',
       'subject_topic','language_topic')
GROUPS=('kept_class','changed_class','total','left_vs_strong','right_vs_strong')
NAMES=(*CASES,'topic','rewrite')


def split(a,b,start):
    assert a.shape==b.shape==start.shape
    active=a!=start
    return np.stack([a,b,np.where(active,a,b),np.where(active,b,a),start])


def contribution(scores):
    joint=allocate(scores[:,:4])
    return np.column_stack([joint,scores[:,0]-scores[:,4],scores[:,1]-scores[:,4]])


def tally(a,b,base,y):
    # How many correct choices were protected, recovered from a wrong incumbent or lost?
    x=a==y;u=b==y;v=base==y
    return dict(got_back=int((x&~u&~v).sum()),avoided_damage=int((x&~u&v).sum()),
         created_damage=int((~x&u&v).sum()),missed_repair=int((~x&u&~v).sum()),
         win=int((x&~u).sum()),loss=int((~x&u).sum()),unequal=int((a!=b).sum()),
         different_both_wrong=int(((a!=b)&~x&~u).sum()))


def pack(t):
    z=origin(t,CLOSE,PRIMARY);d=result(PAIR,t,CLOSE);base=z['pred']
    y=training(t)[z['ix']];k=z['p'].shape[-1]
    np.testing.assert_array_equal(d['ids'],z['ids'])
    f=WITNESSES.parent/(t+'.json')
    assert read(WITNESSES)['files'][t]==sha(f)
    evidence=read(f)['receipts']
    groups=[];reports=[];log=[]
    for name in CASES:
        ai,bi=DIRECT_EFFECTS[name]
        a=pick(d,ai);b=pick(d,bi)
        groups.append(split(a['pred'],b['pred'],base))
        both=(*map(lambda r:r['pred'],(a,b)),base)
        for j,seed in enumerate((*SEEDS,'majority')):
            x,u,v=[vote(q,k)if seed=='majority'else q[j]for q in both]
            stats=tally(x,u,v,y)
            reports.append(dict(task=t,contrast=name,seed=seed,n=len(y),**stats))
            if seed=='majority'and name==LABEL:
                for i in np.flatnonzero((x!=u)|(x!=v)):
                    log.append(dict(task=t,day=str(d['dates'][i]),id=str(z['ids'][i]),
                       y=int(y[i]),prior=int(v[i]),agent=int(x[i]),auto=int(u[i]),
                       different_receipt=evidence[ai].get(str(i))!=evidence[bi].get(str(i))))
    return dict(y=y,k=k,forecasts=np.stack(groups),dates=d['dates'].tolist()),reports,log


def calculate(d,w):
    f=d['forecasts'];m,arms,r,n=f.shape
    unique,codes=np.unique(f.reshape(-1,n),axis=0,return_inverse=True)
    score=matrices(d['y'],unique,d['k'],w)[:,:,0]
    summary=score[:,codes.reshape(-1)].reshape(len(w),m,arms,r).mean(-1)
    x={key:contribution(summary[:,i])for i,key in enumerate(CASES)}
    x['topic']=.5*(x['subject_topic']+x['language_topic'])
    x['rewrite']=.5*(x['trained_rewrite']+x['plain_rewrite'])
    return np.stack([x[name]for name in NAMES],axis=1)


def summarize(total,t,length):
    for j,case in enumerate(NAMES):
        for i,component in enumerate(GROUPS):
            v=total[:,j,i]
            lo,hi,_=evaluator.bounds(v)
            left,right,_=evaluator.bounds(v,len(NAMES)*len(GROUPS))
            yield dict(task=t,contrast=case,component=component,block=length,
                change=float(v[0]),lo=lo,hi=hi,adjusted_lo=left,adjusted_hi=right)


def run():
    flag=STORAGE/'complete.json';tic=monotonic()
    cfg=dict(algorithm=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),supplied=sha(WITNESSES),
         setup=sha(SETUP),predictions=sha(snapshot(PAIR,CLOSE)),reps=REPS,lengths=list(BLOCKS),
         code=[sha(Path(m.__file__))for m in (value_separation,value_pairs)])
    if flag.exists():assert read(flag)['spec']==cfg;return
    data={};measures=[];rows=[];examples=[]
    for t in TASKS:
        data[t],a,b=pack(t);rows.extend(a);examples.extend(b)
    for length in BLOCKS:
        w=time_blocks({t:q['dates']for t,q in data.items()},CLOCK,length,REPS)
        total=0.
        for t,d in data.items():
            v=calculate(d,w[t])
            measures.extend(summarize(v,t,length));total+=v
        total/=len(TASKS)
        measures.extend(summarize(total,'equal7',length))
        if length==BLOCKS[0]:
            for j,name in enumerate(NAMES):
                print(name,*(round(100*v,4)for v in total[0,j]),flush=True)
    publish(flag,dict(spec=cfg,scores=table(STORAGE/'credit.csv',measures),
         counts=table(STORAGE/'counts.csv',rows),cases=table(STORAGE/'decisions.csv',examples),
         seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    ArgumentParser().parse_args();run()

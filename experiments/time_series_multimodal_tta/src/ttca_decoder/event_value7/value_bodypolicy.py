"""Learn both no-purchase and no-change. Equivalent returned text cannot have query-dependent credit."""
from value_searchrevision import (INITIAL,TRAIN,CLOSE,AUTO,MECHANICAL,MARGINAL,RAW,STANDARD,
    SEED,SEEDS,TASKS,SPEC,ROOT,OUT,SETUP,np,sha,Path,read,publish,monotonic,utc,digest,lru_cache,Counter,
    ArgumentParser,table,checked,manifest,labels,load,lookup,text,signature,visible,query,READY,informative,
    MISTAKE,COLD,SHAM,PLAIN,UPDATE,HIDDEN,SHIFT,KEYWORD,TREATMENTS,feedback,EPSILON)
from value_keywordclean import SECOND,LEDGER,final,BAG
from value_bodyresponse import ids,experience,prior,CONFIG,codes,save_npz,MAXIMUM,ENOUGH
from value_linecredit import direction,take,possible,bids,LEARN,FIX
from value_purchases import value
import value_searchrevision,value_bodyresponse,value_linecredit,value_purchases

HOME=ROOT/'policy'
PRICED=HOME/'complete.json'
WAYS=(MISTAKE,UPDATE,MISTAKE+KEYWORD,UPDATE+KEYWORD)
UNTOLD=(PLAIN,PLAIN+KEYWORD)
NEGATIVE=(SHAM,SHAM+KEYWORD,SHIFT,SHIFT+KEYWORD)


def catalogue(rows):
    def fetch(names):return [i for i,q in enumerate(rows)if q['author']in names and q['status']==READY]
    return dict(machine=fetch(AUTO),both=fetch(AUTO)+fetch(WAYS),agent=fetch(WAYS),plain=fetch(UNTOLD),
                old=fetch((MISTAKE,)),updated=fetch((UPDATE,)),unscored=fetch((HIDDEN,)),
                words=fetch((UPDATE+KEYWORD,)),negative=fetch(NEGATIVE),raw=fetch((RAW,)))


def counts(columns,slots):
    # A single day contributes one unit even if the machine issued several identical probes.
    weights=np.zeros(slots.shape)
    for i,r in enumerate(slots):
        seen=set()
        for j in columns:
            if r[j]<0 or r[j]in seen:continue
            weights[i,j]=1.
            seen.add(r[j])
        weights[i]/=max(1.,len(seen))
    return weights


def decisions(approval,signal):
    assert len(approval)==2
    return approval[(signal>0).astype(int)]&(signal!=0.)


def admission(h,weight):
    # One post-retrieval decision per direction for all questions, trained only on machine receipts.
    gate=[]
    for side in (-1.,1.):
        w=weight*(h['direction']==side)
        positive=float((h['brier']*w).sum())>EPSILON
        safe=(h['net']*w).sum()>=-EPSILON
        gate.append(positive and safe)
    return np.array(gate,bool)


def settle(t):
    rows,d=checked(SECOND,t,TRAIN);assert rows==final()[t]
    z,ix,y=prior(t)
    h=experience(t,d['result'])
    j=h['ix']
    assert min(z['times'][j])>=max(v['before']for v in feedback()[t].values())
    assert (h['mature']>h['first']).all() and (h['available']<h['first']).all()
    slots=codes(load(TRAIN),d['result'][j])
    a=counts(ids(rows),slots)
    allow=admission(h,a)
    keep=decisions(allow,h['direction'])
    selected=h|dict(gate=allow,raw_gain=h['brier'],raw_net=h['net'],
            brier=np.where(keep,h['brier'],0.),net=np.where(keep,h['net'],0.),accepted=keep&h['active'])
    # Attempted days stay in the denominator. A rejection earns the value of doing nothing.
    del selected['allow']
    report=[]
    fee,_=value(selected['brier'],selected['net'],selected['active'],np.ones((1,len(j))))
    for k,r in enumerate(rows):
        report.append(dict(**r,decisions=len(j),read=int(h['reported'][:,k].sum()),
            admitted=int(selected['accepted'][:,k].sum()),raw=float(h['brier'][:,k].sum()),
            raw_net=float(h['net'][:,k].sum()),gain=float(selected['brier'][:,k].sum()),
            net=float(selected['net'][:,k].sum()),price=float(fee[0,k]),allow_lower=bool(allow[0]),
            allow_raise=bool(allow[1]),earliest=int(z['times'][j[0]]),latest=int(z['end'][j[-1]])))
    return selected,report


def spec():
    return dict(terms=sha(LEDGER),seed=SEED,seeds=list(SEEDS),learning=sha(manifest(SECOND,TRAIN)),
        model=sha(CONFIG),script=sha(Path(__file__)),policy=list(WAYS),machine=list(AUTO),limit=float(MAXIMUM),
        source=[sha(Path(m.__file__))for m in (value_searchrevision,value_bodyresponse,value_linecredit,value_purchases)])


def prices():
    tx=monotonic();cfg=spec()
    if PRICED.exists():assert read(PRICED)['spec']==cfg;return
    file={};report=[]
    for t in TASKS:
        if t not in informative():continue
        f=HOME/(t+'.json');r=f.with_suffix('.npz')
        if not f.exists():
            h,rows=settle(t)
            save_npz(r,**h)
            publish(f,dict(spec=cfg,hash=sha(r),rows=rows))
        m=read(f)
        assert m['hash']==sha(r)and m['spec']==cfg
        file[t]=sha(f);report+=m['rows']
        print(utc(),t,len(m['rows']),sum(x['price']>0 for x in m['rows']),
              m['rows'][0]['allow_lower'],m['rows'][0]['allow_raise'],flush=True)
    publish(PRICED,dict(spec=cfg,records=file,offers=table(PRICED.with_suffix('.csv'),report),
                       seconds=monotonic()-tx,utc=utc()))


@lru_cache(7)
def records(t):
    x=read(PRICED);f=HOME/(t+'.json');r=f.with_suffix('.npz')
    assert x['spec']==spec()
    if t not in informative():return {}
    assert x['records'][t]==sha(f)and read(f)['hash']==sha(r)
    with np.load(r,allow_pickle=False)as g:return dict(g)


def assign(groups,valid,score,fallback):
    # Earned prices are nonnegative. The raw gain acts as a tie-break only in compulsory controls.
    n=len(valid)
    skip=np.full(n,-1,int)
    if not len(groups):return skip.copy(),skip.copy()
    j=np.array(groups,int)
    chosen=j[np.argmax(score[:,j],axis=1)]
    active=valid&(np.max(score[:,j],axis=1)>0.)
    forced=j[np.argmax(fallback[:,j],axis=1)]
    return np.where(active,chosen,-1),np.where(active,chosen,np.where(valid,forced,-1))


def choose(t,z):
    rows=final()[t];h=records(t)
    groups=catalogue(rows);p=z['p'].mean(0)
    ok=possible(z)
    score=bids(h,p,LEARN);fallback=bids(h,p,FIX)
    planned={k:assign(a,ok,score,fallback)for k,a in groups.items()}
    agent,force=planned['agent'];auto,require=planned['machine']
    both=planned['both'][0]
    assert np.all((both==agent)|(both==auto))
    def same(names,calendar):
        a=planned[names][1]
        return np.where(calendar>=0,a,-1)
    pro=same('machine',agent);peer=same('machine',both)
    np.testing.assert_array_equal(pro>=0,agent>=0)
    np.testing.assert_array_equal(peer>=0,both>=0)
    closed={k:a for k,(a,b)in planned.items()}
    return closed|dict(matched=pro,paired=peer,forced=force,robot=same('machine',force),
         volume=same('agent',auto),opportunity=require)


if __name__=='__main__':ArgumentParser().parse_args();prices()

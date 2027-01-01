"""Do two paid actions actually return different evidence? Match exact IDs, not vocabulary or costs."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss

FOLDER=OUT/'diagnosis'/'exposure'
LOCK=FOLDER/'complete.json'
EQUAL=tuple(key+'_'+name for key,values in TESTS.items()for name in values)
DIRECT=tuple('direct_'+name for name in STRONG)
CELLS=tuple('factor_'+name for name in FACTOR)
PAIRS=tuple((g,a,b)for g,arms in TESTS.items()for a,b in combinations(arms,2))


def profile(t,s):
    note=ROOTPAY/s/'complete.json';a=read(note)
    assert a['source']==sha(snapshot(PAIR,s))
    f=note.parent/(t+'.json')
    assert a['files'][t]==sha(f) and read(f)['result']==sha(f.with_suffix('.npz'))
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as d:return dict(d)


def identify(c,q,h,i,j,fee):
    e=h['material'];cut=int(h['clock'][i]);query=h['keys'][j]
    route=query['channel'];n=int(e['bill'][i,j])
    assert 0<fee<=n and e['hit'][i,j]and 0<e['at'][i,j]<cut
    if route==DESK:
        k=int(e['id'][i,j])
        assert fee==1 and press()['time'][k]==e['at'][i,j]<cut
        return route,(k,)
    if route==CROWD:
        words=tuple(query['words'])
        term=None if words==ALL else ' '.join(words)
        a=match(c,q,cut,term,cap=n)
        assert len(a)==n and a[0]==e['latest'][i,j]and a[-1]==e['id'][i,j]
        v=panel(q['at'][a],q['vote'][a],cut)
        np.testing.assert_allclose(e['raw'][i,j],v,atol=1.e-6)
        return route,tuple(map(int,a[:fee]))
    assert route==DIGITS
    return route,(int(j),int(e['id'][i,j]),int(fee))


def context(t,s):
    cases,keys,d=topics(t,s)
    z=state(t,s)
    return dict(cases=cases,keys=keys,material=d,clock=z['times'],ids=z['ids'])


def action(h,ledger,c,q,arms=EQUAL):
    v={};memory={}
    for k in arms:
        out={}
        for i in np.flatnonzero(ledger[k+'_used']):
            ix=int(ledger[k+'_choice'][i]);n=int(ledger[k+'_used'][i])
            key=(int(i),ix,n)
            assert ix>=0
            if key not in memory:memory[key]=identify(c,q,h,i,ix,n)
            out[int(i)]=memory[key]
        v[k]=out
    return v


def compare(t,ledger,h,v):
    z=result(PAIR,t,CLOSE)
    p=origin(t,CLOSE,PRIMARY)['p']
    for group,left,right in PAIRS:
        a,b=(group+'_'+k for k in (left,right))
        one,two=(pick(z,k)for k in (a,b))
        j=ledger[a+'_choice'];k=ledger[b+'_choice']
        np.testing.assert_array_equal(ledger[a+'_used'],ledger[b+'_used'])
        np.testing.assert_array_equal(j>=0,k>=0)
        assert set(v[a])==set(v[b])
        use=ledger[a+'_used']>0
        diff=np.zeros(len(use),bool)
        sources=Counter()
        for i in v[a]:
            u,docs=v[a][i];w,other=v[b][i]
            assert u==w and len(docs)==len(other)
            diff[i]=docs!=other
            sources[u]+=1
        assert not (diff&(j==k)).any()and not np.any(diff&~use)
        post=(np.abs(one['p']-two['p']).max((0,2))>1.e-12)
        changed=(one['pred']!=two['pred']).any(0)
        np.testing.assert_array_equal(one['p'][:,~use],p[:,~use])
        np.testing.assert_array_equal(two['p'][:,~use],p[:,~use])
        yield dict(task=t,group=group,left=left,right=right,n=len(j),asked=int((j>=0).sum()),
             read=int(use.sum()),different_order=int((j!=k).sum()),active_order=int(((j!=k)&use).sum()),
             different_content=int(diff.sum()),exact_return=int((use&~diff).sum()),
             same_order=int(((j==k)&use).sum()),post=int(post.sum()),
             same_return_post=int((~diff&post).sum()),same_return_decision=int((~diff&changed).sum()),
             different_return_decision=int((diff&changed).sum()),changed=int(changed.sum()),
             press=sources[DESK],discussion=sources[CROWD],digits=sources[DIGITS])


def run():
    tic=monotonic();cfg=dict(code=sha(Path(__file__)),balances=sha(ROOTPAY/CLOSE/'complete.json'),
       stage=CLOSE,seed=SEED,seeds=list(SEEDS),archive=sha(INDEX),topics=sha(searched(CLOSE)),
       library=sha(RELEASES))
    if LOCK.exists():
        assert read(LOCK)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    rows=[];files={}
    with open_terms()as (c,q):
        for t in TASKS:
            ledger=profile(t,CLOSE);h=context(t,CLOSE)
            v=action(h,ledger,c,q)
            rows.extend(compare(t,ledger,h,v))
            f=FOLDER/(t+'.json')
            proof={a:{str(i):digest([k,index])for i,(k,index)in items.items()}for a,items in v.items()}
            content=dict(spec=cfg,receipts=proof)
            if not f.exists():publish(f,content)
            assert read(f)==content
            files[t]=sha(f)
    for g,a,b in PAIRS:
        z=[r for r in rows if (r['group'],r['left'],r['right'])==(g,a,b)]
        print(g,a,b,*(sum(r[k]for r in z)for k in ('asked','read','active_order','different_content',
                 'post','changed','same_return_decision','different_return_decision')),flush=True)
    publish(LOCK,dict(spec=cfg,files=files,table=table(FOLDER/'coverage.csv',rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':ArgumentParser().parse_args();run()

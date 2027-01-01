"""Pair one frozen-reader search with older and automatic queries at identical exposure."""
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
from value_liveissue import (ROOT,SERIAL,COLUMNS,combine,load,path,ledger)
from value_lexbid import (TRIAL as TOPIC,MAIN,BRIDGE,schedule,decide,T0,T1,T2,LLM,
    LEXICAL,COMMON,volume,truncate,billed,matched,restricted,service_count)
from value_amendbid import TRIAL as EDITED,CROSS
from value_invoice import TRIAL as INVOICE,ROOTPAY
import value_liveissue,value_lexbid,value_amendbid,value_invoice
from value_livebid import (TRIAL as ISSUE,DETAIL as CATALOG,RESEARCH,SEEDLING,BASE,OPEN,CURRENT,
    COVERED,GRANDFATHER,MODES,fixed)
from value_exposure import identify,connection
from value_bearing import (quote,sanitize,social,ORDERS,OPTIONS,WIDTH,Model,prompt,answers as earlier,
    load as original,SYMBOLS,REVISION,LIMIT,SYSTEM,MODEL_CACHE,hardware,ExitStack,flock,LOCK_EX,LOCK_NB)
from value_bearingcheck import changed,support
from value_concordance import corpus,CATALOGUE
from value_lexbid import TRIAL as LEXICAL_STUDY
import value_livebid,value_bearing,value_bearingcheck
from value_data import CACHE

PLACE=ROOT/'matched'
LOCAL=CACHE/'matched_editions'
CANDIDATES={RESEARCH:'autonomous',SEEDLING:'original',BASE:'statistical'}
FREE='open'
EVEN='even'
EARLIER='earlier'
VERBS=(FREE,EVEN,EARLIER)
MEASURE=tuple(x+'_'+y for x in CANDIDATES.values()for y in VERBS)


def exposure(t,s):
    d=result(ISSUE,t,s);q=result(INVOICE,t,s)
    for k in ('ix','ids','times','dates'):np.testing.assert_array_equal(q[k],d[k])
    f=CATALOG/s/(t+'.npz')
    assert sha(f)==read(f.with_suffix('.json'))['blob']
    r=ROOTPAY/s/(t+'.npz')
    assert sha(r)==read(r.with_suffix('.json'))['result']
    with np.load(f,allow_pickle=False)as h:
        bills={k:h[k+'_'+GRANDFATHER+'_bill']for k in MODES}
    with np.load(r,allow_pickle=False)as h:
        former=h['direct_statistical_used'];np.testing.assert_array_equal(former,h['direct_actor_used'])
    amount=np.minimum.reduce(list(bills.values()))
    assert np.all(amount<=former)
    assert not np.any((amount!=former)&(amount>0))
    res={k:pick(d,k)for k in (PRIOR,PRIMARY)}
    fees={}
    for k,label in CANDIDATES.items():
        a=pick(d,k+'_'+GRANDFATHER);p=pick(d,k+'_'+OPEN)
        org=pick(q,'direct_statistical')if k==BASE else p
        np.testing.assert_array_equal(a['request'],p['request'])
        np.testing.assert_array_equal(org['request'],p['request'])
        full=label+'_'+FREE
        res[full]=a;fees[full]=bills[k]
        # No discussion post changed under the new index. Reuse the already truncated output.
        new=a.copy();short=(bills[k]>amount)&(amount>0)
        if short.any():
            assert k==BASE
            for field in ('p','pred','step'):
                new[field]=new[field].copy()
                np.testing.assert_array_equal(a[field][:,short],p[field][:,short])
                new[field][:,short]=org[field][:,short]
        for name,target in [(EVEN,new),(EARLIER,org)]:
            sign=label+'_'+name
            out=changed(target,res[PRIMARY],amount>0)
            out['observed']=np.broadcast_to(amount>0,out['asked'].shape).copy()
            res[sign]=out;fees[sign]=amount
            np.testing.assert_array_equal(target['observed'][0][amount>0],True)
            strict(origin(t,s,PRIMARY),out)
    return d,res,fees


def config(s):
    return dict(phase=s,policy=sha(snapshot(ISSUE,s)),matched=sha(snapshot(INVOICE,s)),
       expenses=sha(CATALOG/s/'complete.json'),truncation=sha(ROOTPAY/s/'complete.json'),
       code=sha(Path(__file__)),vocabulary=sha(CATALOGUE),forecast=sha(path(s)),
       stage=sha(acquired(s)),width=WIDTH,seed=SEED,seeds=list(SEEDS),
       program=[sha(Path(m.__file__))for m in (value_bearing,value_bearingcheck,value_livebid,value_lexbid)])


def mark(s):return PLACE/s/'complete.json'
def body(s):return LOCAL/(s+'.json')
def sign(s):return PLACE/s/'judgments.json'


def assemble(s):
    cfg=config(s);f=mark(s)
    if f.exists():load_(s);return
    start=monotonic();LOCAL.mkdir(mode=0o700,parents=True,exist_ok=True)
    data={};lookup={};logs=[];bodies=corpus();news=press()
    with open_terms()as(c,q),connection()as src:
        for t in TASKS:
            d,methods,fees=exposure(t,s)
            keys,_,_,live,older=combine(t,s)
            old=inventory(t,s)[3]
            orders={};cache={}
            base=methods['autonomous_even']['request'][0]
            for k in MEASURE:
                current=not k.endswith('_'+EARLIER)
                h=dict(keys=keys,material=live if current else old,clock=d['times'])
                item=methods[k];a=item['request'][0];cost=fees[k]
                np.testing.assert_array_equal(a>=0,base>=0)
                for j,b in zip(a,base,strict=True):
                    if b>=0:assert keys[j]['channel']==keys[b]['channel']
                logs.append(dict(task=t,method=k,n=len(a),asked=int((a>=0).sum()),
                           delivered=int((cost>0).sum()),fee=int(cost.sum()),**service_count(h,a,cost)))
                indices=['']*len(a)
                for i in np.flatnonzero(cost>0):
                    j=int(a[i]);n=int(cost[i]);key=int(i),j,n,bool(current and older[i,j])
                    if key not in cache:cache[key]=identify(c,q,h,int(i),j,n)
                    route,ids=cache[key];words=keys[j]['words'];stamp=int(d['times'][i])
                    profile=digest([t,stamp,route,words,ids]);seen=int(h['material']['at'][i,j])
                    if profile not in data:
                        if route==DESK:
                            idx=ids[0];header,text=bodies[idx]
                            title=str(news['publisher'][idx])+' '+str(news['channel'][idx])+' '+header[:120]
                            excerpt=quote(text,words)
                        elif route==CROWD:
                            title='anonymous SPY fund messages, newest first, not verified news'
                            excerpt=social(src,q,ids,stamp)[:WIDTH]
                        else:assert route==DIGITS;title='numerical observation';excerpt=''
                        data[profile]=dict(task=t,cutoff=stamp,issued=seen,source=sanitize(title),service=route,
                            length=n,words=words,receipt=digest([route,ids]),span=excerpt)
                    assert data[profile]['length']==n and data[profile]['issued']==seen<stamp
                    indices[i]=profile
                orders[k]=indices
            lookup[t]=orders
        content=dict(record=data,orders=lookup)
    if body(s).exists():assert read(body(s))==content
    else:publish(body(s),content)
    spent=table(f.parent/'counts.csv',logs)
    publish(f,dict(spec=cfg,private=sha(body(s)),fees=spent,utc=utc(),seconds=monotonic()-start))
    print(utc(),len(data),'unique packets',round(monotonic()-start,2),flush=True)


@lru_cache(2)
def load_(s):
    a=read(mark(s))
    assert a['spec']==config(s)and a['private']==sha(body(s))
    return read(body(s))


def assignment(s):
    # The calibration archive contains a previous audit of these exact queries and receipts.
    # Every key binds the timestamp, search terms, and ordered IDs after truncation.
    h=load_(s);reuse={}
    if s==CLOSE:
        older=original(s)['record'];oldvotes=earlier(s)
        for k,r in h['record'].items():
            if k in oldvotes:
                assert r==older[k]
                reuse[k]=oldvotes[k]
    work={};mapping={}
    for k,r in h['record'].items():
        if not r['span']or k in reuse:continue
        ids=[]
        for order in ORDERS:
            text=prompt(r,order);i=Model.key(text,len(order))
            assert work.setdefault(i,(text,len(order)))==(text,len(order))
            ids.append(i)
        mapping[k]=ids
    return reuse,work,mapping


def settings(s):
    return dict(inputs=sha(mark(s)),code=sha(Path(__file__)),revision=REVISION,temperature=0.,top_p=1.,
         system=digest(SYSTEM),tokens=LIMIT,order=[list(a)for a in ORDERS],seed=SEED,seeds=list(SEEDS),
         old=sha(value_bearing.response(s))if s==CLOSE else None)


def review(s,physical):
    if sign(s).exists():votes(s);return
    tic=monotonic();reuse,work,mapping=assignment(s)
    print(utc(),len(reuse),'reuse',len(mapping),'new',len(work),'requested judgments',flush=True)
    if physical is None:return
    assert not (OUT/'frozen.json').exists()
    with ExitStack()as stack:
        guard=stack.enter_context((MODEL_CACHE/'run.lock').open('a+'));flock(guard,LOCK_EX|LOCK_NB)
        # ustc: the permitted physical 0/1 are CUDA 2/3. Verify again before loading.
        hardware(physical)
        engine=Model(MODEL_CACHE/'probabilities.sqlite',physical);stack.callback(engine.close)
        v=dict(engine.run('scope_changes_'+s,list(work.values())))
        assert set(work)==set(v)
        publish(sign(s),dict(spec=settings(s),device=engine.device,ids=mapping,values=v,
           identity=digest(v),seconds=monotonic()-tic,utc=utc()))


@lru_cache(2)
def votes(s):
    a=read(sign(s));reuse,work,mapping=assignment(s)
    assert a['ids']==mapping and a['spec']==settings(s)
    assert set(work)==set(a['values'])and digest(a['values'])==a['identity']
    return reuse|{k:value_bearing.unpack([a['values'][j]for j in ids])for k,ids in mapping.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('action',choices=('assemble','review'))
    p.add_argument('stage',choices=PHASES);p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    assemble(a.stage)if a.action=='assemble'else review(a.stage,a.physical)

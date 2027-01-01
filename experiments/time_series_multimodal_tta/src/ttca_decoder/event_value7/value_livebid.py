"""Freeze request opportunities, then isolate the effect of updating the archive and the reader."""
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

TRIAL='livebid'
DETAIL=ROOT/'comparison'
RESEARCH='agent'
SEEDLING='writer'
BASE='automatic'
ENDPOINT='choice'
OPEN='as_issued'
COVERED='held'
GRANDFATHER='keep_reader'
CURRENT='current'
MODES=(RESEARCH,SEEDLING,BASE)
SIGNED='retrained'
LIMITED='fixed'
COUNTER='current_auto'
AGAIN='current_writer'


def prior(t,s):
    p=result(EDITED,t,s);m=result(INVOICE,t,s)
    np.testing.assert_array_equal(p['ids'],m['ids'])
    a={RESEARCH:pick(p,CROSS),SEEDLING:pick(m,'open_actor'),BASE:pick(m,'open_statistical')}
    checks=a[RESEARCH]['asked']
    for x in a.values():np.testing.assert_array_equal(x['asked'],checks)
    return p,a


def forecast(t,s,z):
    old,reachable=prior_data(t,s,z)
    keys=old['keys'];h=ledger(t)
    assert h['settled'].max()<z['times'].min()
    cols=np.flatnonzero(load(t,TRAIN)['stale'].any(0))
    if len(cols):
        ref=load(t,TRAIN)['columns'][cols]
        lo,hi=band(h|dict(readings=h['readings'][:,ref]),z['p'].mean(0))
        reachable=reachable.copy()
        reachable[:,ref]=possible(z,lo,hi)
    return old,old|dict(memo=h),reachable


def read_with(z,h,earlier,docs,cols):
    x=measure(docs,h['keys'])if h['keys']else earlier['x']
    memo=h['memo']
    delta=earlier['moves'].copy();used=earlier['active'].copy()
    if len(cols):
        new,use=infer(memo['pre'],memo['truth'],memo['readings'][:,cols],z['p'].mean(0),x[:,cols])
        delta[:,cols]=new;used[:,cols]=use
    assert not np.any(delta[~used])and not np.any(used&~docs['hit'])
    return h|dict(moves=delta,active=used,evidence=docs,x=x)


def fixed(t,s,z,old,new):
    initial=prior_read(t,s,z,old)
    _,_,_,d,a=combine(t,s)
    columns=load(t,TRAIN)['columns'][load(t,TRAIN)['stale'].any(0)]
    changed=np.flatnonzero(a.any(0))
    keep=read_with(z,old,initial,d,changed)
    next_=read_with(z,new,keep,d,columns)
    for key in ('active','moves'):
        np.testing.assert_allclose(keep[key][~a],initial[key][~a],rtol=1.e-11,atol=1.e-13)
    return initial,keep,next_,a


def quality(h,z):
    ph=priced(h,z)
    assert ph['conditional'].shape==(len(z['ix']),len(h['keys']))
    return ph


def select(h,z,meta,reachable):
    q=schedule(h,z,meta,reachable)
    a=q[MAIN];b=q[BRIDGE]
    c=np.where((a>=0)&(b>=0),b,a)
    return {SIGNED:c,COUNTER:q[COMMON],AGAIN:a,'current_statistical':q[LEXICAL]}


def record(root,config,orders):
    case=dict(spec=config,orders={k:v.tolist()for k,v in orders.items()})
    if root.exists():assert read(root)==case
    else:publish(root,case)


def settings(s):
    return dict(stage=s,code=sha(Path(__file__)),initial=sha(snapshot(EDITED,s)),
        comparison=sha(snapshot(INVOICE,s)),train=sha(path(TRAIN)),archive=sha(path(s)),
        seed=SEED,seeds=list(SEEDS),dependency=[sha(Path(m.__file__))for m in
           (value_liveissue,value_lexbid,value_lexprice,value_invoice,value_amendbid,value_actionloss)])


def suite(t,s):
    z=origin(t,s,PRIMARY);ref,initial=prior(t,s)
    before,fresh,reach=forecast(t,s,z)
    left=quality(before,z);right=quality(fresh,z)
    stored={k:item['request'][0]for k,item in initial.items()}
    adaptive=select(fresh,z,right,reach)
    orders=stored|adaptive
    root=DETAIL/s
    record(root/(t+'_orders.json'),settings(s),orders)
    original,changed,new,stale=fixed(t,s,z,before,fresh)
    old_cost=billed(original,stored);spent=billed(new,orders)
    affected={}
    for key,r in stored.items():
        expired=np.zeros(len(r),bool)
        i=np.flatnonzero(r>=0);expired[i]=stale[i,r[i]]
        affected[key]=expired
        assert np.all(old_cost[key][~expired]==spent[key][~expired])
        assert np.all(spent[key][expired]<=1)
    allowed=matched(spent,MODES)
    truncated=truncate(z,new,stored,spent,{k:allowed for k in stored})
    output={k:pick(ref,k)for k in (PRIOR,PRIMARY)}
    log=[];receipts={};cache={}
    for mode in (OPEN,COVERED,GRANDFATHER,CURRENT,LIMITED,'renewed'):
        selection=adaptive if mode=='renewed'else stored
        for k,req in selection.items():
            sign=k if mode=='renewed'else k+'_'+mode
            expired=affected.get(k,np.zeros(len(req),bool))
            quantity=spent[k];b=quantity
            reader,meta=new,right
            if mode==OPEN:
                b=quantity=old_cost[k];reader=original
                x=initial[k]
            elif mode==COVERED:
                b=quantity=old_cost[k];reader=original
                x=initial[k].copy()
                # A consumed but superseded result is not incorporated.
                for field in ('p','pred','step'):
                    x[field]=x[field].copy()
                    x[field][:,expired]=0 if field=='step'else z[field][:,expired]
            else:
                if mode==GRANDFATHER:reader,meta=changed,left
                if mode==LIMITED:b=allowed
                key=(id(reader),digest([req.tolist(),b.tolist()]))
                if key not in cache:cache[key]=restricted(z,reader,meta,req,quantity,b,truncated)
                x=cache[key]
            output[sign]=x
            strict(z,x)
            if mode==GRANDFATHER:
                np.testing.assert_allclose(x['p'][:,~expired],initial[k]['p'][:,~expired],rtol=1.e-10,atol=1.e-12)
            if mode!=COVERED:np.testing.assert_array_equal(x['observed'][0],b>0)
            log.append(dict(task=t,method=sign,n=len(req),asked=int((req>=0).sum()),
                        raw=int(quantity.sum()),paid=int(b.sum()),delivered=int((b>0).sum()),
                        old_hit_replaced=int(expired.sum()),**service_count(reader,req,b)))
            receipts[sign+'_bill']=b
            receipts[sign+'_previously_older']=expired
    f=root/(t+'.json');blob=f.with_suffix('.npz')
    if not blob.exists():save_npz(blob,**receipts)
    else:
        with np.load(blob,allow_pickle=False)as x:
            for k,v in receipts.items():np.testing.assert_array_equal(x[k],v)
    packet=dict(config=settings(s),blob=sha(blob),row=log)
    if f.exists():assert read(f)==packet
    else:publish(f,packet)
    return output


def run(s):
    freeze(TRIAL,s,settings(s),suite,False)
    f=DETAIL/s/'complete.json'
    if not f.exists():
        rows=[x for t in TASKS for x in read(f.parent/(t+'.json'))['row']]
        publish(f,dict(spec=settings(s),files={t:sha(f.parent/(t+'.json'))for t in TASKS},
                forecast=sha(snapshot(TRIAL,s)),bills=table(f.with_suffix('.csv'),rows)))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)

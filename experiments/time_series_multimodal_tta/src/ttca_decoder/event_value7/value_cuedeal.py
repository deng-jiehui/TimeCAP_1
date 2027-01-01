"""Before asking, can the writer name a specific detail that paid for itself on earlier receipts?"""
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
from value_data import CACHE
from value_actionloss import partitions
from value_speechbank import BLOCK
from value_forumposts import FINAL
from value_entrant import informative
from scipy.sparse import csr_matrix
import value_forumposts
from value_underlay import (ROOT,LOCAL,marker as token_stamp,text_ok,catalogue,orders,counts)
from value_demands import roots as funded
from value_purchases import ENOUGH
from value_actionloss import REGULARIZATION,condition
import value_underlay,value_demands
from value_crosscue import (NOTES,WRITING,READY,ARM,FAKE,HITS,AUTO,FAKEAUTO,COLD,
    MODELS,GROUPS,ANSWER,FLOOR,WORDS,CAP,recipes,lessons,control as mechanical)
from value_livebid import TRIAL as INITIAL,RESEARCH,GRANDFATHER,BASE as AUTOSEARCH
from value_purchases import weights,post_value
from value_actionloss import MAXIMUM
from value_backcast import moved
import value_livebid,value_crosscue
from value_cuefacts import seal as evidence,load as facts,AREA,RULES,MATCH
from value_assimilate import RIDGE
from value_skills import logits
from scipy.special import softmax
import value_cuefacts
from value_cueprice import (FROZEN,GAIN,ALONE,FULL,KEEP,SOLO,PREFIX,METHODS,project,
                   record as past,centered,expand)
import value_cueprice
from value_cuejudge import TRIAL as BASE_,accept,inspect,replace
from value_livebid import forecast as earlier,fixed,quality
from value_invoice import billed,matched,service_count,restricted
from value_lexbid import truncate
import value_cuejudge,value_invoice,value_lexbid

TRIAL='cuedeal'
DEST=ROOT/'bargain'
ANY='both'
AI='written'
STAT='statistical'
OPEN='best'
CAUSE='earned'
PEEK='probe'
INCLUDE=(ARM,FAKE,HITS,COLD,AUTO,MATCH)
RUNS=[(scope,k)for scope in (AI,STAT,ANY)for k in INCLUDE]
GO=AI+'_'+ARM
CORE=(GO,AI+'_'+FAKE,AI+'_'+AUTO,STAT+'_'+ARM,STAT+'_'+AUTO,ANY+'_'+ARM,ANY+'_'+AUTO)
SURPLUS='opportunity'
ACTIVE='price'
PAIRED=(GO,AI+'_'+FAKE,AI+'_'+AUTO,STAT+'_'+AUTO,SOLO,PREFIX)


def pool(grid,columns,pair):
    if pair==ANY:return np.ones(len(columns),bool)
    sources=[T1,T2]if pair==AI else [T0]
    entries={int(a)for g in sources for a in grid[g].ravel()if a>=0}
    return np.isin(columns,list(entries))


def plan(g,h,w,a,grid,keys,tests=RUNS):
    result={};count={}
    col=g['columns'][::len(RULES)]
    if not len(col):
        return {scope+'_'+k:a.copy()for scope,k in tests}
    service=np.asarray([q['channel']for q in keys])
    offered=(a>=0)[:,None]&(service[a,None]==service[col][None])
    q=np.arange(len(a))
    old=h['brier'][:,col];net=h['net'][:,col];ok=h['active'][:,col]
    shared=w*0.+1.
    stamps=accept(g,w)
    for scope,k in tests:
        d=RULES.index(k);use=slice(d,None,len(RULES))
        supported=stamps[:,use]&(g['price'][use]>EPSILON)[None]&pool(grid,col,scope)[None]
        # Verify the total purchase against both zero actions. Compare the new clue against
        # simply reading this same topic. Include unilateral non-hits in every aggregate.
        benefit=old+g['gain'][:,use];effect=net+g['net'][:,use]
        joint=ok|g['hits'][:,use]
        lower=credibility(benefit,effect,joint,w)[0]
        global_=credibility(benefit,effect,joint,shared)[0]
        price=np.where(offered&supported,np.sqrt(lower*global_),0.)
        j=price.argmax(1)
        assigned=np.where(price[q,j]>EPSILON,col[j],a)
        np.testing.assert_array_equal(assigned>=0,a>=0)
        np.testing.assert_array_equal(service[assigned],service[a])
        result[scope+'_'+k]=assigned
    return result


def initial(t,s):
    g=result(BASE_,t,s)
    q={k:pick(g,k)for k in (PRIOR,PRIMARY,SOLO,PREFIX)}
    a=q[SOLO]['request'][0]
    return q,a


def settings(s):
    return dict(code=sha(Path(__file__)),origin=sha(snapshot(BASE_,s)),pay=sha(FROZEN),initial=sha(fresh(TRAIN)),
      data=sha(evidence(s)),seed=SEED,seeds=list(SEEDS),budget='one at the same time and service',
      dependencies=[sha(Path(m.__file__))for m in (value_cuejudge,value_cueprice,value_livebid,value_purchases,
                       value_invoice,value_lexbid)])


def positions(t,s,z,a):
    before,new,_=earlier(t,s,z)
    old=past(t);h=new['memo'];w=weights(z['p'].mean(0),h['prob'])
    choices=plan(old,h,w,a,new['grid'],new['keys'])
    return before,new,old,choices,w


def save(f,v):
    if f.exists():assert read(f)==v
    else:publish(f,v)


def run_one(t,s):
    tic=monotonic();z=origin(t,s,PRIMARY)
    out,a=initial(t,s)
    before,new,old,choices,w=positions(t,s,z,a)
    choices[SOLO]=a;choices[PREFIX]=out[PREFIX]['request'][0]
    cfg=settings(s);details=DEST/s
    m=details/(t+'_order.json')
    save(m,dict(spec=cfg,ids=z['ids'].tolist(),orders={k:q.tolist()for k,q in choices.items()}))
    _,reader,_,_=fixed(t,s,z,before,new)
    q=quality(before,z)
    spend=billed(reader,choices);fees=matched(spend,PAIRED)
    for k in PAIRED:
        for i,j in enumerate(choices[k]):
            if j>=0:assert reader['keys'][j]['channel']==reader['keys'][a[i]]['channel']
    allowed={k:fees for k in PAIRED}
    views=truncate(z,reader,{k:choices[k]for k in PAIRED},spend,allowed)
    good=accept(old,w);g=facts(t,s)
    vector,d=expand(g)
    stats=[];cache={};bills={}
    def read_one(k,amount):
        order=choices[k]
        code=digest([order.tolist(),amount.tolist()])
        if code not in cache:cache[code]=restricted(z,reader,q,order,spend[k],amount,views)
        return cache[code]
    for name,u in choices.items():
        base=read_one(name,spend[name])
        if name in (SOLO,PREFIX):
            np.testing.assert_allclose(base['p'],out[name]['p'],rtol=1.e-10,atol=1.e-12)
            base=out[name]
        else:
            out[name]=base
            _,k=name.split('_',1)
            bump,steps=inspect(vector,d,old,good,k,u,g['columns'])
            assert np.all(~steps['hit']|base['observed'][0])
            out[ACTIVE+'_'+name]=replace(z,base,bump,steps['earned'])
        if name in PAIRED:
            # Price effects use natural delivery. Isolate retrieval alone at equal read volume.
            out['matched_'+name]=read_one(name,fees)
        changed=(u!=a)
        alt=out.get(ACTIVE+'_'+name,base)
        stats.append(dict(task=t,arm=name,n=len(a),attempts=int((u>=0).sum()),replaced=int(changed.sum()),
            delivered=int(base['observed'][0].sum()),material=int(spend[name].sum()),joint=int(fees.sum()),
            altered=int((out[SOLO]['p']!=base['p']).any((0,2)).sum()),
            classified=int((out[SOLO]['pred']!=base['pred']).any(0).sum()),
            additional=int((alt['p']!=base['p']).any((0,2)).sum()),
            **service_count(reader,u,spend[name])))
        bills[name]=spend[name]
    f=details/(t+'.json');p=f.with_suffix('.npz');bills['equal']=fees
    if not p.exists():save_npz(p,**bills)
    else:
        with np.load(p,allow_pickle=False)as prev:
            for k,v in bills.items():np.testing.assert_array_equal(prev[k],v)
    save(f,dict(spec=cfg,plan=sha(m),bill=sha(p),rows=stats))
    print(utc(),t,len(cache),round(monotonic()-tic,2),flush=True)
    return out


def run(s):
    freeze(TRIAL,s,settings(s),run_one,False)
    f=DEST/s/'complete.json'
    if not f.exists():
        summary=[r for t in TASKS for r in read(f.parent/(t+'.json'))['rows']]
        publish(f,dict(spec=settings(s),summary=table(f.with_suffix('.csv'),summary),trial=sha(snapshot(TRIAL,s))))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    x=ArgumentParser();x.add_argument('stage',choices=PHASES)
    run(x.parse_args().stage)

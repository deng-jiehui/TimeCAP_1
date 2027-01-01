"""Compare topic authors and term writers on fixed opportunities as well as free allocations."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice
from value_gatesample import TRIAL as COMPRESSED
from value_reachability import read_ as bound,seal as limits
from value_paidgate import AGENT as ISSUED,ENDOGENOUS,prospective,mask
from value_purchases import BETTER,POST,SEPARATE
import value_gatesample,value_paidgate,value_reachability
from value_specimens import experiences,PANEL,pairs as matched_pairs
from value_briefing import good,language,rewrite,ticket
from value_beats import book,reword
from value_topicviews import (clean_terms,send,zeros,FIELDS,LEN,issued,participants,observed)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import token_score
from value_streamtext import MARK as STREAM
from value_speechbank import SIGN as ARCHIVE
from value_editor import context as description
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from datetime import datetime,timezone
import value_specimens,value_briefing,value_beats,value_seek,value_recipe
import json,re,os
from value_linguist import (ZONE,INVENTORY,T0,T1,T2,WRITERS,WORDS,CONCEPT,BASE,PRF,LLM,
                     METHODS,SOURCES,ingredients,archive_counts,offers,neighbors)
import value_linguist
from value_authorship import DRAFTS,FIRST,SECOND,ASK,load as authored,manifest
from value_topicviews import subset,stemming,frequencies
import value_authorship
from value_lexfetch import (INDEX,SELECT,BASELINE,PEOPLE,STAGES,address,phase as search_done,
          retrieve as purchased,taskfile)
from value_actionloss import partitions as rounds_
from value_reachability import band,possible
import value_lexfetch
from value_lexprice import (PRICE,TRAINED,ledger as ability,prepare,observe)
from value_topicviews import panel,match as posts
from value_invoice import (restricted,billed,service_count,matched)
import value_lexprice

PLAN=ZONE/'bids'
BID='payoff'
NUMERIC='numeric'
ALL='all'
PLAIN_TOPIC='plain'
TARGET='prior'
MAIN='authored_query'
LEXICAL='paired_associated'
RAW_AGENCY='authored_literal'
TRAINED_QUERY='revised_query'
BRIDGE='join'
FULL='all_phrases'
PURE='all_automatic'
COMMON='with_model_bank'
EQUALITY=('paired_associated','paired_query','authored_associated','authored_query')
SECONDARY=('paired_literal','paired_query','authored_literal','authored_query')
SLOTS=('model','auto')
GROUPS={'model':EQUALITY,'auto':EQUALITY,'raw':SECONDARY}
PANEL_NAMES=(*WRITERS,'joined')


def proposal(h,z,meta,author,words,scope=None):
    n=len(z['ix'])
    pairs=h['grid'][author]
    if not len(pairs):return np.full(n,-1,int),np.full(n,-1,int),np.zeros(n)
    x=pairs[:,0];y=pairs[:,METHODS.index(words)]
    # An unavailable optional phrasing leaves the original query available.
    y=np.where(y>=0,y,x)
    classes=np.asarray([v[0]for v in h['tags']],int)
    services=np.asarray([v[2]for v in h['tags']],str)
    quality=meta[DYNAMIC]
    i=np.arange(n);prob=meta['p'][:,classes]
    scores=.5*(quality[:,x]+quality[:,y])*np.sqrt(np.maximum(0.,prob*(1.-prob)))
    scores[:,x<0]=-np.inf
    raw=.5*(meta['raw'][:,x]+meta['raw'][:,y])
    scores=np.where((scores<=EPSILON)&(x[None]>=0),.1*EPSILON*np.tanh(raw),scores)
    if scope is not None:
        valid=(scope[:,None]==services[None])
        scores=np.where(valid,scores,-np.inf)
    j=scores.argmax(1)
    a=x[j];b=y[j]
    order=np.where(quality[i,b]>quality[i,a]+EPSILON,b,a)
    valid=(a>=0)&np.isfinite(scores[i,j])
    return np.where(valid,order,-1),np.where(valid,j,-1),np.where(valid,quality[i,order],0.)


def decide(h,z,meta,reachable,author,words,required=None):
    if not len(h['keys']):return np.full(len(z['ix']),-1,int)
    scope=None
    if required is not None:
        service=np.asarray([a['channel']for a in h['keys']],str)
        scope=service[required]
    a,_,strength=proposal(h,z,meta,author,words,scope)
    if required is None:
        return np.where((strength>EPSILON)&reachable[np.arange(len(a)),a],a,-1)
    assert ((a>=0)|(required<0)).all()
    return np.where(required>=0,a,-1)


def pool(h,z,meta,reachable,versions,cols):
    take={int(j)for v in versions for col in cols for j in h['grid'][v][:,col]if j>=0}
    for j,entry in enumerate(h['keys']):
        if entry['channel']==CROWD and tuple(entry['words'])==('<latest>',):take.add(j)
    chosen=np.array(sorted(take),int)
    return best(meta[DYNAMIC]*reachable,chosen[:,None])[0]


def schedule(h,z,meta,reach):
    orders={author+'_'+k:decide(h,z,meta,reach,author,k)
            for author,k in product(WRITERS,METHODS)}
    orders[PURE]=pool(h,z,meta,reach,(T0,),(0,1))
    orders[COMMON]=pool(h,z,meta,reach,(T1,),(0,2))
    orders[FULL]=pool(h,z,meta,reach,WRITERS,(0,1,2))
    # Compare affordable bids by the selected query score. A slot may propose a new topic,
    # abstain, or keep the existing wording. Ties keep the incumbent.
    a=orders[MAIN];b=orders[TRAINED_QUERY]
    if len(h['keys']):
        u=meta[DYNAMIC];i=np.arange(len(a))
        replace=(b>=0)&((a<0)|(u[i,b]>u[i,a]+EPSILON))
        orders[BRIDGE]=np.where(replace,b,a)
    else:orders[BRIDGE]=a
    for group,arms in GROUPS.items():
        base=orders[LEXICAL if group=='auto'else MAIN]
        for arm in arms:
            topic,words=arm.split('_')
            q=decide(h,z,meta,reach,topic,words,base)
            if arm==('paired_associated'if group=='auto'else MAIN):np.testing.assert_array_equal(base,q)
            assert np.array_equal(q>=0,base>=0)
            assert all(h['keys'][j]['channel']==h['keys'][v]['channel']for j,v in zip(q,base)if j>=0)
            orders[group+'_'+arm]=q
    return orders


def volume(h,orders):
    spent=billed(h,orders)
    actual=spent.copy()
    for name,arms in GROUPS.items():
        names=[name+'_'+k for k in arms]
        fee=matched(spent,names)
        for k in names:actual[k]=fee
    return spent,actual


def truncate(z,h,orders,spent,amounts):
    marks=set()
    for k,a in orders.items():
        for i in np.flatnonzero((amounts[k]>0)&(amounts[k]<spent[k])):
            marks.add((int(i),int(a[i]),int(amounts[k][i])))
    if not marks:return {}
    views={}
    with open_terms()as (c,q):
        for i,j,size in sorted(marks):
            terms=h['keys'][j]
            assert terms['channel']==CROWD
            cut=int(z['times'][i]);query=tuple(terms['words'])
            found=posts(c,q,cut,None if query==('<latest>',)else ' '.join(query),cap=size)
            assert len(found)==size and found[0]==h['evidence']['latest'][i,j]
            assert found[-1]>h['evidence']['id'][i,j]
            views[i,j,size]=float(panel(q['at'][found],q['vote'][found],cut)[2])
    return views


def settings(s):
    return dict(code=sha(Path(__file__)),clock=s,training=sha(TRAINED),acquisition=sha(search_done(s)),
           policy=sha(snapshot(COMPRESSED,s)),seed=SEED,seeds=list(SEEDS),
           program=[sha(Path(x.__file__))for x in (value_lexprice,value_invoice,value_purchases,
                value_lexfetch,value_assimilate,value_actionloss,value_trials)])


def run_one(t,s):
    z=origin(t,s,PRIMARY)
    data_,reach=prepare(t,s,z);meta=priced(data_,z)
    orders=schedule(data_,z,meta,reach)
    ref=result(COMPRESSED,t,s);old=pick(ref,ISSUED)
    np.testing.assert_array_equal(orders[MAIN],old['request'][0])
    root=PLAN/s;start=root/(t+'_order.json')
    specification=dict(config=settings(s),orders={k:v.tolist()for k,v in orders.items()})
    if start.exists():assert read(start)==specification
    else:publish(start,specification)
    h=observe(t,s,z,data_)
    spent,used=volume(h,orders)
    views=truncate(z,h,orders,spent,used)
    output={k:pick(ref,k)for k in (PRIOR,PRIMARY,ISSUED,'numbers_reach','pooled_reach')}
    cache={}
    for label,a in orders.items():
        key=digest([a.tolist(),used[label].tolist()])
        if key not in cache:
            cache[key]=restricted(z,h,meta,a,spent[label],used[label],views)
        output[label]=cache[key]
    for k,v in old.items():np.testing.assert_allclose(output[MAIN][k],v,rtol=1.e-10,atol=1.e-12)
    # Same order and dose must be identical even when the prompt or price history differs.
    for group,arms in GROUPS.items():
        for j,a in enumerate(arms):
            for b in arms[:j]:
                p,q=[group+'_'+x for x in (a,b)]
                equal=orders[p]==orders[q]
                np.testing.assert_array_equal(output[p]['p'][:,equal],output[q]['p'][:,equal])
    summary=[]
    for name,a in orders.items():
        use=used[name]
        summary.append(dict(task=t,method=name,n=len(a),asked=int((a>=0).sum()),
            read=int((use>0).sum()),truncated=int((use<spent[name]).sum()),delivered=int(use.sum()),
            raw=int(spent[name].sum()),**service_count(h,a,use)))
    blob=root/(t+'.npz')
    packet={k+'_'+v:b for k,g in (('ordered',orders),('billed',spent),('used',used))for v,b in g.items()}
    if not blob.exists():save_npz(blob,**packet)
    else:
        with np.load(blob,allow_pickle=False)as prev:
            for k,v in packet.items():np.testing.assert_array_equal(prev[k],v)
    f=blob.with_suffix('.json');rec=dict(cfg=settings(s),source=sha(start),data=sha(blob),rows=summary)
    if f.exists():assert read(f)==rec
    else:publish(f,rec)
    return output


TRIAL='lexbid'


def run(s):
    freeze(TRIAL,s,settings(s),run_one,False)
    done=PLAN/s/'complete.json'
    if not done.exists():
        files={t:sha(done.parent/(t+'.json'))for t in TASKS}
        rows=[r for t in TASKS for r in read(done.parent/(t+'.json'))['rows']]
        publish(done,dict(cfg=settings(s),files=files,predictions=sha(snapshot(TRIAL,s)),
                costs=table(done.with_suffix('.csv'),rows)))
    else:assert read(done)['cfg']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)

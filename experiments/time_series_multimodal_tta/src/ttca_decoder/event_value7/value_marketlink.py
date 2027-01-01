"""Resolve natural-language searches to a source, an observable and its horizon. Leave failures unfilled."""
from value_data import (np,Path,read,sha,digest,monotonic,utc,publish,save_npz,table,ArgumentParser,
   SEED,SEEDS,TASKS,SPEC,OUT,CACHE,DAY,lru_cache,Counter,defaultdict,data,SETUP,
   training,vote,stats,prefix,input_path,limits)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_pricedesk import (SHELF,AREA_,SIGNED,PREVIOUS,CASH,OPTION,ADDED,EARLY,TRAIN,CLOSE,
       PHASES,ALL,catalogue,get,DELIVERY)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_purchases import weights,value,ENOUGH,post_value
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_firmness import origin,PRIOR,PRIMARY
from value_backcast import delivery,absent,moved
from value_reachability import band,possible
import value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate
from value_wager import COST,PAID,setup,prices,joined,utility,frames
from value_seek import (write,request,REVISION,SYSTEM,LIMIT,w)
from value_recipe import verify
from value_topicviews import stemming
from value_speechbank import BLOCK as STOPWORDS
import value_wager,value_seek,value_recipe,value_topicviews
import re,json
from value_briefdesk import (CASES,SUBJECT,GROUND,PROPOSE,SHIFT,NOSCORE,UNTOLD,SIMPLE,WROTE,NUM,PAGES,
           caption,context,first,proposals,cases,show)
from value_fundindex import ASSETS
from itertools import product
import value_briefdesk

TARGET=AREA_/'editor'/'binding.json'
TERM=re.compile('[a-z0-9]+')
MINUTES=re.compile(r'\b(\d{1,3})[\s-]*(?:m|min(?:ute)?s?)\b',re.I)
AGG={'mean':('mean','average','avg'),'maximum':('maximum','peak','highest','max'),
     'minimum':('minimum','lowest','min'),'change':('change','difference','delta'),
     'last':('last','latest','final'),'observed':()}
REMOVE=set(STOPWORDS)-{'last','first','more','less'}
OPEN='subject'
WORDS='rewrite'
OPTIONS=(OPEN,WORDS)
SYMBOL='search'
MISSING='unmatched'
METHOD='literal words, anchors and measures receive equal group influence'
SIZES=(30,60)
LINKS={'old':'existing','added':'added'}


def terms(text):
    return set(stemming(x)for x in TERM.findall(text.lower())if x not in REMOVE)


def render(r):
    core=terms(r['source'])
    other=terms(r['title'])
    technical=terms(r['field']+' '+r['quantity'])
    detail=terms(' '.join(AGG[r['summary']])+' '+r['axis']+' '+r['service'])
    return core,technical,detail,other


def restrict(meta,query):
    # Explicit tickers and station call signs are hard constraints. No substitute tick or place.
    lex=set(TERM.findall(query.lower()))
    symbols=set(x.lower()for x in ASSETS)|{'vix'}
    named=(lex&symbols)|{x for x in lex if re.fullmatch('k[a-z]{3}',x)}
    lengths=set(map(int,MINUTES.findall(query)))
    eligible=[]
    for j,d in enumerate(meta):
        product=set(TERM.findall((d['source']+' '+d['title']).lower()))
        if not named<=product:continue
        if lengths and (d['family']not in ADDED or lengths!={d['window']}):continue
        if 'spy'in named and lex&{'options','option','puts','calls','straddle'} and d['family']!=OPTION:continue
        if 'session'in lex and d['family']in ADDED and d['window']!=0 and not lengths:continue
        eligible.append(j)
    return eligible


@lru_cache(7)
def language(t):
    records=catalogue(t)[0]
    index=[render(k)for k in records]
    wc=Counter(w for m in index for w in set.union(*m))
    idf={w:np.log1p((len(index)+1)/(f+1))for w,f in wc.items()}
    return records,index,idf


def resolve(t,query):
    rows,index,idf=language(t);q=terms(query)
    choices=[]
    for j in restrict(rows,query):
        groups=index[j]
        overlaps=[q&a for a in groups]
        source,measure,qualifier,topic=overlaps
        if not (source or topic)or not measure:continue
        used=set.union(*overlaps)
        if len(used)<2:continue
        # Ties never depend on which sources returned at this date.
        s=sum(sum(idf[t]for t in sorted(x))/np.sqrt(max(1,len(v)))for x,v in zip(overlaps,groups))
        choices.append((float(s),len(used),-j))
    return -max(choices)[2]if choices else -1


def question(t,j,tag,name,value,r):
    status,query=value
    idx=resolve(t,query)if status==SYMBOL else -1
    selected=catalogue(t)[0][idx] if idx>=0 else {}
    return dict(task=t,case=j,tag=tag,query_type=name,aim=r['a'],opponent=r['b'],origin=r['page'],
          action=status if status!=SYMBOL or idx>=0 else MISSING,keywords=query,index=idx,
          in_examples=idx in show(r,tag),early_accepted=idx in r['accepted'],
          service=selected.get('service',''),family=selected.get('family',''),source=selected.get('source',''),
          field=selected.get('field',''),window=selected.get('window',-1),summary=selected.get('summary',''))


def settings():
    return dict(code=sha(Path(__file__)),initial=sha(CASES),prompts=[sha(SUBJECT),sha(GROUND)],
            method=METHOD,assets=list(ASSETS),seeds=list(SEEDS),seed=SEED,archive=sha(SIGNED))


def assemble():
    cfg=settings();start=monotonic()
    if TARGET.exists():assert read(TARGET)['spec']==cfg;return
    out=[]
    for t,j,d,k,raw,worded in proposals():
        for name,x in zip(OPTIONS,(raw,worded)):out.append(question(t,j,k,name,x,d))
    publish(TARGET,dict(spec=cfg,rows=out,inventory=table(TARGET.with_suffix('.csv'),out),
                         seconds=monotonic()-start,utc=utc()))
    for name in OPTIONS:
        for k in WROTE:
            rows=[r for r in out if r['tag']==k and r['query_type']==name]
            print(name,k,dict(Counter(r['action']for r in rows)),
              sum(r['in_examples']for r in rows),sum(r['early_accepted']for r in rows))


@lru_cache(7)
def assigned(t):
    a=read(TARGET)
    assert a['spec']==settings()and a['inventory']==sha(TARGET.with_suffix('.csv'))
    return [r for r in a['rows']if r['task']==t]


if __name__=='__main__':ArgumentParser().parse_args();assemble()

"""One statement per paid question. No fuzzy fallback from an unknown subject to an unrelated series."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,AXES,SMOOTH,EPS,CAP,MEAN,
             MARGINAL,MINIMUM,matrix,partitions,proportions,move,load,mark as indexed,signal,inventory)
from value_assimilate import limit
from value_repoll import INCUMBENTS,benchmark
from value_check import brier
from scipy.special import expit,logit,softmax,ndtr
from value_backcast import delivery,moved
import value_partition,value_repoll
from value_crossings import (HOME,EARLIER,SECOND,HOLDOUT,WEIGHT,DIAGONAL,SUPPORT,
          RANK,GAP,WEAK,WAVE,TYPES,CLIP,BATCH,FLOOR,seal,open_,receipts,orientation,fit_,moves)
from value_scout import (setup as scenario,write,w,REVISION,SYSTEM,LIMIT,request,verify)
from value_outline import (combined,parse,title)
from value_readbid import note as earlier_feedback
from value_finder import reports as earlier_reports
from value_conditions import value
import value_crossings,value_scout,value_outline,value_readbid,re,csv
from value_pledge import (ROOT,LEARNED,CONTROL,SHUFFLE,WRITERS,ACTIVE,INDEX,WIDTH,TOLL,EVIDENCE,
     BASE,SUMMARY,memory,earned,opportunities,old,shortlist,label,cards,subject,draft,messages,
     jobs,field,settings,decisions)
import value_pledge

PATH=ROOT/'receipt'
CODES=re.compile(r'[a-z]+[0-9]+[a-z]+|[0-9]+|[a-z]+')
BLOCK=set('of the to a an at for in by or and is its new last before after cutoff next decision value '
    'current nearest latest during hr hour min minute window time within prior period official search data '
    'today report previous published historic recent print index figure day price reading'.split())
STOP=set('word share term mention frequency measure printed measurement quantity'.split())
GROUPS={'min':'minute','h':'hour','hr':'hour','pct':'percent','max':'maximum','minima':'minimum',
        'vs':'versus','avg':'mean','change':'difference'}
CLAIM=0
AUTOMATIC='automatic'
NONE='absent'
UNSEEN='unobserved'
MISSING='miss'
REJECT='decline'
SENTINEL=-1
COSTS=('issuer','any','fee','field','open')
TARGETS=('trained','untrained','displaced','auto')
PRINCIPAL='enforced'
SEPARATOR=3


def units(q,remove=BLOCK):
    # Tokenize digit spans separately, preserving their exact values.
    words=[w[:-1]if len(w)>3 and w.endswith('s')and not w.endswith(('us','ss'))else w
           for w in CODES.findall(q.lower())]
    return frozenset(GROUPS.get(w,w)for w in words)-remove


def declared(q):
    return frozenset(re.findall(r'\b[A-Z]{3,7}\d?\b',q))


def index(meta):
    result=[]
    for r in meta:
        sector=units(r['issuer'],set())
        heading=units(r['title'],set())
        key=units(r['term'])
        stamp=units(r['axis'])
        alias=declared(r['issuer']+' '+r['title'])
        result.append((sector,heading,stamp,key,alias))
    return result


def overlap(q,t):
    return len(q&t)/max(1.,(len(q)*len(t))**.5)


def matching(rows,phrase,mode='full'):
    # Any unmatched required token in the subject blocks the result. Exact IDs must refer to the same publication.
    act,issuer,request=phrase
    if act!='search':return []
    head=units(issuer)-STOP
    # "official dates" remains a legitimate publication family even with minimal wording.
    if not head:head=units(issuer,set())
    aliases=declared(issuer)
    ask=units(request)
    quantity=ask-STOP
    if not head or not ask:return []
    numbered={x for x in quantity if x.isdigit()}
    essential=quantity-numbered
    matches=[]
    for j,(who,topic,clock,key,tags)in enumerate(rows):
        if mode!='loose':
            if not head<=(who|topic)or not aliases<=tags:continue
            if mode=='full'and not(head&who or head&topic):continue
            if mode!='issuer':
                if not numbered<=(clock|key):continue
                if essential and not essential&(clock|key):continue
                if mode=='full':
                    if not essential<=(clock|key|who|topic):continue
                    if numbered and {x for x in clock if x.isdigit()}-numbered:continue
                if not essential and not numbered:continue
        elif not (head&(topic|who)or ask&(clock|key)):continue
        fit=overlap(head,who)+overlap(head,topic)*.5
        precision=overlap(quantity,clock|key)+overlap(quantity,key)
        matches.append((j,fit if mode=='issuer'else fit+precision))
    return matches


@lru_cache(14)
def catalog(t):
    rows=load(t,EARLIER)[0]
    return rows,index(rows)


@lru_cache(10000)
def query(t,phrase,mode='full'):
    return tuple(matching(catalog(t)[1],phrase,mode))


def rank_(pairs,prior,a,rating='joint'):
    if not pairs:return -1
    indices,relevance=map(np.array,zip(*pairs))
    price=prior[indices,a]
    if rating=='joint':strength=price*relevance
    elif rating=='match':strength=relevance
    elif rating=='price':strength=price
    else:raise KeyError(rating)
    if np.max(strength)<=FLOOR:return -1
    return int(indices[np.argmax(strength)])


def assign(t,s,v=LEARNED,method=ACTIVE,metric=BASE,binding='full',rating='joint'):
    x=draft(t,s)
    costs=earned(t,method,metric)
    seq=decisions(s,v)[t]
    out=np.full(len(x),-1)
    events=[]
    for i,(a,q)in enumerate(zip(x,seq,strict=True)):
        if a<0 or q[0]!='search':
            events.append(q[0]);continue
        eligible=query(t,q,binding)
        j=rank_(eligible,costs,a,rating)
        events.append('selected'if j>=0 else ('unprofitable'if eligible else 'unmatched'))
        out[i]=j
    return out,np.array(events)


def nominate(meta,prices,a,j=None,budget='any'):
    valid=np.ones(len(meta),bool)
    if j is not None:
        if j<0:return -1
        if budget=='fee':valid=np.array([d['expense']==meta[j]['expense']for d in meta])
        elif budget=='issuer':valid=np.array([d['issuer']==meta[j]['issuer']for d in meta])
        elif budget=='field':valid=np.array([d['source']==meta[j]['source']for d in meta])
        elif budget!='any':raise KeyError(budget)
    values=np.where(valid,prices[:,a],0.)
    return int(np.argmax(values))if values.max()>FLOOR else -1


def automatic(t,s,method=ACTIVE,metric=BASE,match=None,budget='any'):
    x=draft(t,s)
    costs=earned(t,method,metric)
    meta,_=catalog(t)
    out=np.full(len(x),-1)
    memo={}
    for i,a in enumerate(x):
        if a<0:continue
        j=None if match is None else int(match[i])
        if (a,j)not in memo:memo[a,j]=nominate(meta,costs,a,j,budget)
        out[i]=memo[a,j]
    return out,np.where(out>=0,'selected','declined')


def choice(t,s,v=LEARNED,method=ACTIVE,metric=BASE,mode='full',rating='joint',budget='open'):
    if v==AUTOMATIC:
        return automatic(t,s,method,metric,None if budget=='open'else assign(t,s)[0],budget)
    return assign(t,s,v,method,metric,mode,rating)


@lru_cache(14)
def median(t,s):
    """No current answer is used in the numerical update, only the historical median.
    Keep the purchase itself and report availability for a matched post-acquisition ablation.
    """
    h,z,meta,d=receipts(t,s)
    m=len(h['ix']);x=d['raw'].copy()
    x[m:]=0.
    return np.stack([fit_(h,z,x,d['visible'],a,ACTIVE)[0]
          for a in range(len(matrix(z['p'].shape[-1])))],-1)


def pre(s,v):
    src=decisions(s,v)
    for t in TASKS:
        if t not in informative():continue
        values,events=assign(t,s,v)
        print(t,len(set(src[t])),dict(Counter(events.tolist())),Counter(
          catalog(t)[0][i]['issuer']for i in values if i>=0).most_common(3))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(SECOND,HOLDOUT));p.add_argument('role',choices=WRITERS)
    a=p.parse_args();pre(a.stage,a.role)

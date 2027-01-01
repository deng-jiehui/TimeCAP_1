"""Single-slot paired search comparisons against the same available background at three strengths."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY,
    input_path,limits,prefix,data,stats)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_firmness import origin,PRIMARY,PRIOR
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
from value_measurement import (base as incumbent,CLOUD,MODE)
from value_liveissue import versions,SERIAL
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_wager import joined,frames
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_backcast import delivery,absent,moved
from value_speechbank import (source as articles,articles as recover,ids as visible,signature,BLOCK,SIGN)
from value_topicviews import stemming
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from replay_data import Model,hardware,stamp,flock,LOCK_EX,LOCK_NB
from replay_read import add_neutral
import value_seek,value_speechbank,value_liveissue,value_assimilate
import gzip,re,json,os,sqlite3
from datetime import datetime,timezone
from contextlib import ExitStack,closing
from itertools import product,chain
from hashlib import sha256
from scipy.special import softmax
from scipy.sparse import csr_matrix
from value_passagebank import (ROOT,SECRET,INVENTORY,ARCHIVE,INDEX,CEILING,READER,STARTS,MAX_AGE,
       tokens,key,terms,records,book,docrows,segment,retrieve)
import value_passagebank
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from value_phraseplanseq import (FIRST,LESSONS,WRITER,SIGNED,ASK,MISTAKE,SHAM,COLD,ACTOR,MECHANICAL,RAW,STANDARD,
       OPTIONS,USE,DISPLAY,EXAMPLE,NEEDS,focus,lessons,phrases,early,residual,targets,resolve)
import value_phraseplanseq
from value_directquote import (FILES,CLAIM,CATEGORIES,PARTS,K1,B,WINDOW,WORK,scope,assigned,query_matrix,
          issues,validate,mark as found,load as loaded)
import value_directquote
from replay_data import clean
from value_witnessline import (FOLDER,MODEL_CACHE,LOCK,BODY,SENTENCE,COVER,LENGTH,TITLE,ALL,REMOVED,
       deletion,describe,prompt,prepare as prompts,jobs,stamp_for,validate_values,inference,run,final,unpack)
from unittest.mock import patch
import value_witnessline
from value_directquote import active,scores,allocate
from value_phraseplanseq import SYMBOL,binary,useful,top
from value_actionloss import partitions
from value_firmness import box
from value_purchases import weights,value,ENOUGH
import value_firmness,value_purchases,value_actionloss
from value_addresscue import (SECOND,TRACE,ATTEMPT,ORDERS,CODES,REPAIR,FALSE,NONE,NODRAFT,MENTOR,FREE,
          LIST,BASIC,NAIVE,SUBJECT,TYPED,CONTENT,GUIDES,SIZE,LABEL,prefix_rows,materials,offers,program,names,literal)
from value_deletions import OMISSION,MUTEX
import value_addresscue
from value_telegraph import (PAGE,WIDE,AGENDA,LEADS,UNION,enabled,listing,fetch,check,source_passages)
from value_skills import logits
from value_trials import validate as valid_trial
import value_telegraph
from value_linecredit import (DIARY,VOLUME,FIRM,ALLREAD,NOVEL,DIFFERENCE,DISPLACED,CLOSED,DESIGNS,
   LEARN,FIX,WASTE,GLOBAL,NOHOLD,REROUTE,OPEN,GUARDS,PERSON,ROBOT,DIRECT,TYPE,CURRENCY,JITTER,
   take,voice,report,fit,adjust,value_,direction,consent,price,credit,bids,possible,select,counter,dispatch)
import value_linecredit,value_deletions
from value_linebatch import (ROUTES,PLAIN,RESERVED,INTERVENTIONS,PATHS,base,envelope,metadata,ledger,
     tag,references,ballots,answered,do,study,accounts,settle,old)
import value_linebatch

TRIAL={DIRECT:'linefirst',TYPE:'lineaddress'}
JOINT='pool'
PEER='auto'
HISTORY='original'
EXPOSURE='equal'
ERASE='erase'
CHOICE='choice'
UNPAID='decline'
RETAIN='hold'
RAWTERMS='rawterms'
ONLY='learn'
READINGS={DIRECT:MISTAKE,TYPE:REPAIR}
AUTOMATIC={DIRECT:(MECHANICAL,RAW,STANDARD),TYPE:(MECHANICAL,RAW,STANDARD,WIDE,AGENDA)}
RELATED={DIRECT:(SHAM,COLD,MECHANICAL,RAW,STANDARD),TYPE:(FALSE,NONE,NODRAFT,FREE,LIST,BASIC,NAIVE,SUBJECT,TYPED,CONTENT,MISTAKE)}
ALTERNATIVE=(ALLREAD,NOVEL,DIFFERENCE,CLOSED)
MARK=(PERSON,ROBOT)
INDEX='option'
REPLAY='proposal'


def group(requests,keys):
    return [i for i,h in enumerate(requests)if h['arm']in keys and enabled(h)]


def on_days(top,z,h,options,days,allowed):
    # Preserve all dates. When the automatic policy would decline we charge its best fallback service,
    # still letting it keep the original prediction. Do not take "successful deliveries" as the sample.
    forced=select(z,h,options,FIX,allowed)
    j=np.where(days,np.where(top>=0,top,forced),-1)
    if len(options):np.testing.assert_array_equal(j>=0,days)
    return j


def make(t,s,route,k,package=None):
    requests,d=ledger(t,s,route)
    fitted=ledger(t,TRAIN,route)[0];assert requests==fitted
    if package is None:
        answer,ok=answered(t,s,BODY,route);cover,off=answered(t,s,COVER,route)
    else:answer,ok,cover,off=package
    assert np.array_equal(ok,off)
    z=base(t,s,k);allowed=possible(z)
    np.testing.assert_array_equal(d['segment']>=0,ok)
    assert not (allowed&~envelope(t,s)).any()
    a=group(requests,[READINGS[route]])
    b=group(requests,AUTOMATIC[route])
    x=report(answer,cover,FIRM)
    m=report(answer,cover,CLOSED)
    h=old(route,t,FIRM)
    def choose(cols,p=LEARN,hist=h):return select(z,hist,cols,p,allowed)
    def pay(idx,values=x,control=LEARN,hist=h,mentor=None):
        return dispatch(z,idx,values,ok,hist,control,mentor)
    agent=choose(a);machine=choose(b)
    unified=choose(b+a)
    # Price of adding an autonomous action to the strong set. Exact ties go to the automatic action.
    assert np.all((unified==agent)|(unified==machine))
    auto=on_days(machine,z,h,b,agent>=0,allowed)
    shared=on_days(machine,z,h,b,unified>=0,allowed)
    full=choose(a,FIX)
    out={PERSON:pay(agent),ROBOT:pay(machine),JOINT:pay(unified),PEER:pay(auto),EXPOSURE:pay(shared),
        ERASE:pay(agent,m),JOINT+'_'+ERASE:pay(unified,m),ROBOT+'_'+ERASE:pay(machine,m),
        FIX:pay(full),NOHOLD:pay(agent,control=NOHOLD),WASTE:pay(full,control=WASTE),
        GLOBAL:pay(choose(a,GLOBAL)),REROUTE:pay(choose(a,REROUTE))}
    indices={PERSON:agent,ROBOT:machine,JOINT:unified,PEER:auto,EXPOSURE:shared,FIX:full}
    for r in RELATED[route]:
        partner=counter(requests,agent,r)
        out[r]=pay(choose(group(requests,[r])))
        out[r+'_same']=pay(partner)
        out[r+'_frozen']=pay(partner,mentor=agent)
        indices[r+'_same']=partner
    for p in ALTERNATIVE:
        past=old(route,t,p)
        readings=report(answer,cover,p)
        for key,cols in ((PERSON,a),(ROBOT,b)):
            j=choose(cols,LEARN,past)
            out[key+'_'+p]=pay(j,readings,hist=past)
        # Same question and price, more stringent realization constraint.
        out[p+'_fixed']=pay(agent,readings)
    for key,arm in out.items():strict(z,arm)
    assert np.array_equal(out[PERSON]['request'],out[ERASE]['request'])
    assert np.array_equal(out[PERSON]['observed'],out[ERASE]['observed'])
    assert np.array_equal(out[PERSON]['request']>=0,out[PEER]['request']>=0)
    return out,indices


def suite(t,s,route):
    x=answered(t,s,BODY,route)+answered(t,s,COVER,route)
    out={}
    for k in ROUTES:
        out[k]=absent(base(t,s,k))
        arms,_=make(t,s,route,k,x)
        out.update({k+'_'+j:q for j,q in arms.items()})
    return out


def settings(s,route):
    return dict(script=sha(Path(__file__)),experiment=route,stage=s,seed=SEED,seeds=list(SEEDS),fee=sha(accounts(route)),
            input=sha(references(route,s,BODY)),mask=sha(references(route,s,COVER)),anchors=metadata(s),
            logic=[sha(Path(m.__file__))for m in (value_linecredit,value_linebatch)],
            primary=PERSON,comparators=[ROBOT,JOINT,PEER,EXPOSURE,ERASE],
            normal=FIRM,sensitivity=list(ALTERNATIVE),budget=1,cap=MAXIMUM,decision=LEARN)


def audit(t,s,route):
    forms=result(TRIAL[route],t,s)
    requests,d=ledger(t,s,route)
    a,ok=answered(t,s,BODY,route)
    m,off=answered(t,s,COVER,route)
    assert np.array_equal(ok,off)
    info=[]
    for k in ROUTES:
        z=base(t,s,k)
        for name in (PERSON,ROBOT,JOINT,PEER,EXPOSURE,FIX,*[q+'_same'for q in RELATED[route]]):
            arm=k+'_'+name
            outcome=pick(forms,arm)
            idx=outcome['request'][0]
            actual=take(ok,idx)
            assert (actual==outcome['observed']).all()
            is_requested=idx>=0
            value_changed=(outcome['step']!=0.).any(0)
            label_changed=(outcome['pred']!=z['pred']).any(0)
            assert not np.any(label_changed&~value_changed)
            explicit=(take(a,idx)[:,:-1].max(-1)>take(a,idx)[:,-1])
            implied=(take(m,idx)[:,:-1].max(-1)>take(m,idx)[:,-1])
            gone=explicit&(~implied|(take(a,idx).argmax(-1)!=take(m,idx).argmax(-1)))
            source=take(d['via_title'],idx)
            assert not np.any(value_changed&~explicit)
            models=[requests[i]['arm']for i in idx if i>=0]
            roles=Counter(models)
            item=dict(task=t,arm=arm,n=len(idx),asked=int(is_requested.sum()),
                  no_ask=int((~is_requested).sum()),delivered=int(actual.sum()),miss=int((is_requested&~actual).sum()),
                  outlet=int(source.sum()),literal=int((actual&~source).sum()),explicit=int(explicit.sum()),
                  disappears=int(gone.sum()),abstain=int((actual&~explicit).sum()),veto=int((explicit&~value_changed).sum()),
                  updated=int(value_changed.sum()),decision=int(label_changed.sum()),from_agent=roles[READINGS[route]])
            assert item['explicit']==item['veto']+item['updated']
            assert item['delivered']==item['explicit']+item['abstain']
            assert item['n']==item['no_ask']+item['delivered']+item['miss']
            info.append(item)
    return info


def test(s,route):
    label=TRIAL[route];cfg=settings(s,route)
    freeze(label,s,cfg,lambda t,u:suite(t,u,route),False)
    f=DIARY/route/s/'audit.json'
    if not f.exists():
        toc=monotonic()
        rows=list(chain.from_iterable(audit(t,s,route)for t in TASKS))
        publish(f,dict(spec=cfg,freeze=sha(snapshot(label,s)),report=table(f.with_suffix('.csv'),rows),
                seconds=monotonic()-toc,utc=utc()))
    else:assert read(f)['spec']==cfg and read(f)['freeze']==sha(snapshot(label,s))
    if s==CLOSE:review_calibration(label)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('route',choices=PATHS);p.add_argument('stage',choices=PHASES)
    a=p.parse_args();test(a.stage,a.route)

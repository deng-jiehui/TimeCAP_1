"""Full-path replay of frozen automatic, initial and learned searches with identical call opportunities."""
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
from value_linetrial import (JOINT,PEER,HISTORY,EXPOSURE,ERASE,CHOICE,RETAIN,RAWTERMS,ONLY,READINGS,
        AUTOMATIC,RELATED,ALTERNATIVE,group,on_days,TRIAL as PARENT)
from value_actionloss import control
from value_assimilate import normal,fit_step,shift
import value_linetrial
from value_proposition import (OBSERVER,PROTOCOL,SENTENCES,FACTS,KEYS,SIGNED_,WHAT,AUTHORED,UNCHANGED,
    STYLES,AIMS,roster)
from value_telegraph import remaining,rank,guard
import value_proposition
from value_factfinder import (BUNDLE,READINGS_,SUPPORT,IMPOSSIBLE,BASE as TRUESET,REDO,TREAT,SCOPE,
       tickets,charge,load_ as witness,path as testimony,note as journal,readout as substantiated)
import value_factfinder
from value_conditionedvoice import (CASHBOX,PROPOSITION,GAMES,VISIBLE,TONE,DIAGNOSTICS,PRIMARY_VIEW,
     participants,paths,hypotheses,account,values,prior,learn,file_,paid,apply,responses,accept)
import value_conditionedvoice
from value_facttrade import TRIAL as SECONDARY,columns,substitute
from value_livepair import (load_ as catalog,exposure,mark as acquired,FREE as NATURAL,EVEN as EVENLY,
      CANDIDATES,DESK,CROWD,DIGITS)
from value_fullcost import (clock as itemize,combine as expenses,CONTROL as INIT,OUTCOME as INVOICES)
import value_facttrade,value_livepair,value_fullcost

COUNTER='statistical'
PREVIOUS='original'
PROGRAM='autonomous'
FIRSTS=(PROGRAM,COUNTER,PREVIOUS)
NAMES={PROGRAM:'a',COUNTER:'m',PREVIOUS:'o'}
PARENT_='reported'
DIR=DIARY/'both'
ABSTAIN='none'
EXTRA=(PERSON,PEER,RAW,SHAM,COLD)
CLOSES={PERSON:'a',PEER:'m',RAW:'r',SHAM:'x',COLD:'u',ABSTAIN:'n'}
VERBS=(NATURAL,EVENLY)
TRIAL={DIRECT:'tworeceipts',TYPE:'twoaddress',PROPOSITION:'twofacts'}
COMMON=('first','second','dates','third')
STEPS=(PERSON,PEER)
WITHOUT='unique'


def equivalent(method,k):
    # The address experiment keeps address-specific controls instead of unrestricted queries.
    if k in STEPS:return k
    column={RAW:BASIC,SHAM:FALSE,COLD:NONE}[k]if method==TYPE else k
    return column+'_same'


def common(t,s):
    z=state(t,s)
    fixed=expenses(t,s,INIT,itemize(t,s))
    assert not fixed['fourth'].any()
    bill=np.sum([fixed[k].astype(int)for k in COMMON],axis=0)
    assert len(bill)==len(z['ix'])
    return bill


def matches(t,s,v,h,d,choices,supplies):
    proofs=catalog(s)
    front=proofs['orders'][t]
    key=v+'_'+h
    used=supplies[key];ordered=choices[key]['request'][0]>=0
    tags=front[key]
    assert len(used)==len(tags)
    hashes=[];kind=[]
    for i,c in enumerate(tags):
        if not c:
            assert used[i]==0
            hashes.append('');kind.append('');continue
        r=proofs['record'][c]
        assert r['length']==used[i]and used[i]>0 and r['cutoff']==int(d['times'][i])and r['task']==t
        hashes.append(r['receipt']);kind.append(r['service'])
    assert not np.any((used>0)&~ordered)and set(kind)<={'',DESK,CROWD,DIGITS}
    service=np.array(kind)
    assert not (service==DIGITS).any()
    return dict(call=ordered,news=used*(service==DESK),posts=used*(service==CROWD),proof=np.array(hashes))


def combination(d,first,extra,same,repeated):
    use=first['call'].astype(int)
    amount=extra.astype(int)
    return dict(n=len(d),baseline=int(d.sum()),first=int(use.sum()),second=int(amount.sum()),
          calls=int((d+use+amount).sum()),skipped=int(((d+use+amount)==0).sum()),
          both=int((use*amount).sum()),first_reports=int(first['news'].sum()),first_posts=int(first['posts'].sum()),
          second_reports=int(same.sum()),total_reports=int(first['news'].sum()+same.sum()),
          second_miss=int((extra&~same).sum()),repeat=int((repeated&same).sum()))


def bound(first,evidence,used):
    assert first.shape==evidence.shape==used.shape
    both=(first!='')&(evidence!='')
    return used&both&(first==evidence)


def classify(method,s,t):
    v=result(SECONDARY[method],t,s)
    d,issued,supplies=exposure(t,s)
    np.testing.assert_array_equal(v['ids'],d['ids'])
    bill=common(t,s)
    z0=base(t,s,PRIMARY)
    out={k:issued[k]for k in (PRIOR,PRIMARY)}
    step,observed=responses(method,t,s,VISIBLE)
    book_=paid(method,t,VISIBLE)
    _,delivered=hypotheses(method,t,s)
    indices={k:pick(v,CLOUD+'_'+equivalent(method,k))['request'][0]
        for k in EXTRA}
    reference=indices[PERSON]>=0
    np.testing.assert_array_equal(reference,indices[PEER]>=0)
    overlap=take(observed,indices[PERSON])&take(observed,indices[PEER])
    missing=np.full(len(bill),-1,int)
    indices[ABSTAIN]=missing
    report=[]
    for flag in VERBS:
        same=flag==EVENLY
        exemplar=None
        for candidate in FIRSTS:
            stamp_=candidate+'_'+flag
            first=issued[stamp_]
            proof=matches(t,s,candidate,flag,d,issued,supplies)
            if exemplar is not None:
                np.testing.assert_array_equal(proof['call'],exemplar['call'])
                if same:
                    for name in ('news','posts'):np.testing.assert_array_equal(proof[name],exemplar[name])
            else:exemplar=proof
            z=z0|dict(p=first['p'],pred=first['pred'])
            for second in (*EXTRA,ABSTAIN):
                if candidate!=PROGRAM and second not in (*STEPS,ABSTAIN):continue
                if same and second not in (*STEPS,ABSTAIN):continue
                idx=indices[second]
                received=take(observed,idx)
                j=take(delivered['document'],idx)
                hashes=np.array([digest([DESK,(int(j[i]),)])if ok else ''for i,ok in enumerate(received)])
                keep=overlap if same else received
                actual=keep&received
                if same and second in STEPS:np.testing.assert_array_equal(actual,overlap)
                duplicate=bound(proof['proof'],hashes,actual)
                signs=(flag+'_'+NAMES[candidate]+CLOSES[second])
                variants=[(signs,actual)]
                if second in STEPS:variants.append((signs+'_'+WITHOUT,actual&~duplicate))
                for arm,delivered_ in variants:
                    got=observed&delivered_[:,None]
                    fresh=accept(z,idx,got,step,book_)
                    strict(z,fresh)
                    if flag==NATURAL and candidate==PROGRAM and arm==signs:
                        previous=pick(v,CLOUD if second==ABSTAIN else
                            CLOUD+'_'+equivalent(method,second))
                        for g in ('p','pred','request','observed','step'):
                            np.testing.assert_array_equal(fresh[g],previous[g])
                    out[arm]=fresh
                    report.append(dict(task=t,arm=arm,**combination(bill,proof,idx>=0,actual,duplicate),
                        used=int(np.any(fresh['step']>0.,axis=0).sum()),
                        changes=int(np.any(fresh['pred']!=first['pred'],axis=0).sum()),
                        unseen=int(((idx>=0)&~received).sum()),withheld=int((received&~actual).sum())))
    return out,report


def spec(method,s):
    return dict(method=method,script=sha(Path(__file__)),step_one=sha(acquired(s)),stage=s,
             step_two=sha(snapshot(SECONDARY[method],s)),inputs=sha(file_(method)),seed=SEED,seeds=list(SEEDS),
             common=sha(INVOICES/s/'complete.json'),evidence=[sha(p)for p in paths(s,method)],
             components=[sha(Path(m.__file__))for m in
                (value_fullcost,value_livepair,value_facttrade,value_conditionedvoice)])


def run_(method,s):
    tic=monotonic();cfg=spec(method,s);f=DIR/method/s/'complete.json'
    def one(t,s):
        out,rows=classify(method,s,t)
        target=f.parent/(t+'.json')
        x=dict(rows=rows,spec=cfg)
        if target.exists():assert read(target)==x
        else:publish(target,x)
        return out
    freeze(TRIAL[method],s,cfg,one,False)
    if not f.exists():
        items=[read(f.parent/(t+'.json'))for t in TASKS]
        assert all(i['spec']==cfg for i in items)
        rows=list(chain.from_iterable(i['rows']for i in items))
        publish(f,dict(spec=cfg,digest=sha(snapshot(TRIAL[method],s)),costs=table(f.with_suffix('.csv'),rows),
               utc=utc(),seconds=monotonic()-tic))
    else:assert read(f)['spec']==cfg and read(f)['costs']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL[method])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('method',choices=GAMES);p.add_argument('stage',choices=PHASES)
    a=p.parse_args()
    run_(a.method,a.stage)

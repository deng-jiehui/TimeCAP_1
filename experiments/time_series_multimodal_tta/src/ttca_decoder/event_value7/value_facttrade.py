"""Run the semantic and automatic controls at matched dates without giving either the candidate readout."""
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

TRIAL={DIRECT:'reported',TYPE:'reportedaddress',PROPOSITION:'reportedfact'}
SINGLE='single'
CLAIM='literal'
EARLIER='earlier'
PEAK='warm'
HARD='issued'
EXTRA='broad'
FROZEN='retarget'
RECALLED='masked'
CHARGE='batched'
ACTIVE='active'
AGENT='learned'
AUTO='pooled'
FIXED='automatic'
REUSE='same'
FIELDS=('asked','missing','silent','read','veto','different','changed')


def columns(method,records_):
    if method!=PROPOSITION:
        choices={k:group(records_,[k])for k in RELATED[method]}
        return {PERSON:group(records_,[READINGS[method]]),ROBOT:group(records_,AUTOMATIC[method]),**choices}
    def get(arm,*variants):return [j for j,r in enumerate(records_)if r['arm']==arm
                       and r['form']in variants and enabled(r)]
    return {PERSON:get(MISTAKE,AUTHORED),ROBOT:get(MISTAKE,MECHANICAL,RAW),CLAIM:get(MISTAKE,WHAT),
          EARLIER:get(MISTAKE,UNCHANGED),RAW:get(MISTAKE,RAW),MECHANICAL:get(MISTAKE,MECHANICAL),
          SHAM:get(SHAM,AUTHORED),COLD:get(COLD,AUTHORED),SHAM+'_'+CLAIM:get(SHAM,WHAT),
          COLD+'_'+CLAIM:get(COLD,WHAT)}


def substitute(rows,match_,idx):
    lookup={rows[j]['topic']:j for j in match_}
    assert len(lookup)==len(match_)
    out=np.full(len(idx),-1,int)
    for i in np.flatnonzero(idx>=0):out[i]=lookup.get(rows[idx[i]]['topic'],-1)
    return out


def frozen_map(method,t,s,v,recipient,donor):
    # For each query j use its own prior training distribution. Replace only the observed receipt at s.
    z,ix,y=prior(t)
    p=z['p'][:,ix].mean(0);q=state(t,s)['p'].mean(0)
    x,_=values(method,t,TRAIN,v);obs,ok=values(method,t,s,v)
    assert len(donor)==len(recipient)==len(q)
    result_=np.zeros((*obs.shape,q.shape[1]))
    yes=np.zeros_like(ok)
    samples=np.where((donor>=0)&(recipient>=0))[0]
    j=recipient[samples];control_=donor[samples]
    proxy=np.full_like(obs,np.nan)
    proxy[samples,j]=obs[samples,control_]
    yes[samples,j]=ok[samples,control_]
    d=apply(p,y[ix],x[ix],q,proxy)
    result_[samples,j]=d[samples,j]
    return result_,yes


def one(method,t,s,k,style=VISIBLE):
    rows,doc=hypotheses(method,t,s)
    assert rows==hypotheses(method,t,TRAIN)[0]
    sets=columns(method,rows)
    a=sets[PERSON];b=sets[ROBOT]
    history=paid(method,t,style)
    z=base(t,s,k);elig=possible(z)
    step,got=responses(method,t,s,style)
    def choose(q,policy=LEARN):return select(z,history,q,policy,elig)
    def place(plan,delta=step,seen=got,rule=LEARN):return accept(z,plan,seen,delta,history,rule)
    agent=choose(a);auto=choose(b)
    joint=choose(b+a)
    even=on_days(auto,z,history,b,agent>=0,elig)
    together=on_days(auto,z,history,b,joint>=0,elig)
    assert np.all((joint==auto)|(joint==agent))
    if (agent>=0).any():np.testing.assert_array_equal(even>=0,agent>=0)
    outputs={PERSON:place(agent),ROBOT:place(auto),JOINT:place(joint),PEER:place(even),EXPOSURE:place(together)}
    if style==TONE:return outputs
    force=choose(a,FIX)
    outputs.update({FIX:place(force),NOHOLD:place(agent,rule=NOHOLD),
        WASTE:place(force,rule=NOHOLD),GLOBAL:place(choose(a,GLOBAL)),REROUTE:place(choose(a,REROUTE))})
    if method!=PROPOSITION:
        erased,_=responses(method,t,s,style,COVER)
        outputs[ERASE]=place(agent,erased)
        outputs[ROBOT+'_'+ERASE]=place(auto,erased)
        outputs[JOINT+'_'+ERASE]=place(joint,erased)
    for r,j in sets.items():
        if r in (PERSON,ROBOT):continue
        outputs[r]=place(choose(j))
        same=substitute(rows,j,agent)
        outputs[r+'_'+REUSE]=place(same)
        # Only exchange the reader inputs for arms with an identical question and scoring convention.
        if method!=PROPOSITION or r not in (SHAM,COLD,SHAM+'_'+CLAIM,COLD+'_'+CLAIM):
            if (same>=0).any():
                swapped,observed=frozen_map(method,t,s,style,agent,same)
                # Retain the real requested column even though the reader uses a different prior.
                observed_ix=np.zeros_like(observed);updated=np.zeros_like(swapped)
                indices=np.where(same>=0)[0]
                observed_ix[indices,same[indices]]=observed[indices,agent[indices]]
                updated[indices,same[indices]]=swapped[indices,agent[indices]]
                teach=agent.clip(min=0)
                direction_=direction(z['p'].mean(0),take(swapped,agent)[:,None])[:,0]
                keep=history['allow'][(direction_>0).astype(int),teach]&(direction_!=0.)
                q=take(observed_ix,same)
                outputs[r+'_'+FROZEN]=delivery(z,same,same>=0,q,
                    np.where((q&keep)[:,None],take(updated,same),0.))
            else:outputs[r+'_'+FROZEN]=absent(z)
    for v in outputs.values():strict(z,v)
    return outputs


def suite(t,s,method):
    out={}
    for k in ROUTES:
        out[k]=absent(base(t,s,k))
        for style in DIAGNOSTICS:
            names=one(method,t,s,k,style)
            head=k+'_' if style==VISIBLE else k+'_'+style+'_'
            out.update({head+name:item for name,item in names.items()})
    return out


def params(method,s):
    return dict(stage=s,script=sha(Path(__file__)),trial=TRIAL[method],training=sha(file_(method)),
          code=sha(Path(value_conditionedvoice.__file__)),input=[sha(x)for x in paths(s,method)],
          main=PERSON,reader=VISIBLE,other=list(DIAGNOSTICS),method=method,seed=SEED,seeds=list(SEEDS),
          anchor=metadata(s),opportunity=1)


def audit(t,s,method):
    outcome=result(TRIAL[method],t,s)
    rows,d=hypotheses(method,t,s)
    q,known,score=account(method,t,s,BODY)
    columns_=columns(method,rows)
    actor=columns_[PERSON]
    output=[]
    for k in ROUTES:
        z=base(t,s,k)
        for arm in (PERSON,ROBOT,JOINT,PEER,EXPOSURE,FIX,NOHOLD,WASTE,*[i+'_'+REUSE for i in columns_
              if i not in (PERSON,ROBOT)]):
            item=pick(outcome,k+'_'+arm);ids=item['request'][0];hit=take(q,ids)
            np.testing.assert_array_equal(item['observed'][0],hit)
            voiced=take(known,ids);moved_=(item['step']>0).any(0);changed=(item['pred']!=z['pred']).any(0)
            assert not (moved_&~voiced).any()
            n=len(ids);asked=ids>=0
            counts=[asked,asked&~hit,hit&~voiced,voiced,voiced&~moved_,moved_,changed]
            stats_={name:int(x.sum())for name,x in zip(FIELDS,counts,strict=True)}
            assert stats_['asked']==stats_['missing']+stats_['silent']+stats_['read']
            assert stats_['read']==stats_['veto']+stats_['different']
            output.append(dict(task=t,arm=k+'_'+arm,n=n,**stats_,agent=int(np.isin(ids,actor).sum()),
                  n_docs=len(set(take(d['document'],ids)[hit])),older=int((take(d['age'],ids)[hit]>DAY).sum())))
    return output


def execute(method,s):
    runname=TRIAL[method];cfg=params(method,s);f=file_(method).parent/s/'checked.json'
    freeze(runname,s,cfg,lambda t_,s_:suite(t_,s_,method),False)
    if not f.exists():
        tic=monotonic()
        rows=list(chain.from_iterable(audit(t,s,method)for t in TASKS))
        publish(f,dict(spec=cfg,inputs=sha(snapshot(runname,s)),observations=table(f.with_suffix('.csv'),rows),
             utc=utc(),seconds=monotonic()-tic))
    else:assert read(f)['spec']==cfg and read(f)['inputs']==sha(snapshot(runname,s))
    if s==CLOSE:review_calibration(runname)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('method',choices=GAMES);p.add_argument('stage',choices=PHASES)
    a=p.parse_args();execute(a.method,a.stage)

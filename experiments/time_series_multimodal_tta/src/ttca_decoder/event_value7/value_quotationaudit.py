"""Compare where alternative requests lead before using any forecast outcomes."""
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

CONTACT=FILES/'surfaces'
WITH=(MISTAKE,SHAM,COLD,MECHANICAL,RAW,STANDARD)
COUNTERS=(SHAM,COLD,MECHANICAL,RAW,STANDARD)


def excerpt(j):
    if j<0:return None
    head,text,lo,hi=retrieve(j)
    assert text[lo:hi]==segment(j)
    removal=deletion(text,lo,hi,COVER)
    assert removal==text[:lo]+REMOVED+text[hi:]
    return text[lo:hi],text,removal


def writeout(t,s):
    plans,q=loaded(t,s);db=articles();z=state(t,s)
    descriptions=[];m=defaultdict(dict)
    for i,a in enumerate(plans):
        m[a['topic']][a['arm']]=i
        indices=q['segment'][:,i];docs=q['document'][:,i]
        ok=docs>=0
        rows=np.flatnonzero(ok)
        issued=Counter(str(db['channel'][j])for j in docs[ok])
        ages=q['age'][ok,i]/3600.
        n_query=len(a['words']);matched=q['matched'][:,i];total=int(ok.sum())
        if total:assert n_query>0 and np.all(ages>0.)
        same=miss=0;width=[];assessed=0;exact=0
        for k in rows:
            sentence,context,delete=excerpt(indices[k])
            # Body overlap and matched terms can persist in the headline and context.
            terms_=set(terms(sentence));remaining=set(terms(delete))
            matched_=terms_&set(a['words'])
            assert len(matched_)==matched[k] and matched_
            same+=int(matched_<=remaining)
            miss+=int(not (matched_&remaining))
            width.append(len(sentence));assessed+=len(context)
            exact+=int(q['matched'][k,i]==n_query)
        descriptions.append(dict(task=t,index=i,mode=a['arm'],topic=a['topic'],status=a['status'],
            phrase=a['query'],n=len(ok),terms=n_query,returned=total,all_terms=exact,excerpt=sum(width),
            context=assessed,repeated=same,no_remaining=miss,documents=len(set(docs[ok])),
            channels=json.dumps(dict(issued),sort_keys=True),median_hours=float(np.median(ages))if total else ''))
    positions=[]
    for j,kinds in m.items():
        a=kinds[MISTAKE]
        for v in COUNTERS:
            b=kinds[v]
            segment_=q['segment'];publication=q['document']
            u=segment_[:,a]>=0;w=segment_[:,b]>=0
            both=u&w
            same=(publication[:,a]==publication[:,b])&both
            equal=(segment_[:,a]==segment_[:,b])&both
            rows=np.flatnonzero(same)
            common=sum(excerpt(segment_[k,a])[1]==excerpt(segment_[k,b])[1]for k in rows)
            assert equal.sum()<=common<=same.sum()
            positions.append(dict(task=t,topic=j,alternative=v,n=len(u),both=int(both.sum()),
                same_doc=int(same.sum()),same_read=int(common),same_sentence=int(equal.sum()),
                agent_only=int((u&~w).sum()),other_only=int((w&~u).sum()),both_empty=int((~w&~u).sum())))
    return descriptions,positions


def examine(stage):
    tic=monotonic();f=CONTACT/stage/'complete.json'
    cfg=dict(algorithm=sha(Path(__file__)),queries=sha(found(stage)),bank=sha(INVENTORY),
          reading=sha(Path(value_witnessline.__file__)),seeds=list(SEEDS),seed=SEED)
    if f.exists():assert read(f)['spec']==cfg;return
    stats=[];results=[]
    for t in TASKS:
        a,b=writeout(t,stage);stats+=a;results+=b
    def save_(k,records):return table(f.parent/(k+'.csv'),records)
    reports=dict(queries=save_('queries',stats),matches=save_('matches',results))
    sums=defaultdict(Counter)
    for r in stats:
        sums[r['mode']].update({k:r[k]for k in ('n','returned','all_terms','repeated','no_remaining')})
    publish(f,dict(spec=cfg,summary=sums,files=reports,utc=utc(),seconds=monotonic()-tic))
    for k in sums:print(stage,k,dict(sums[k]))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=PARTS)
    for s in p.parse_args().stage:examine(s)

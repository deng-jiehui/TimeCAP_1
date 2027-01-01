"""Refuse ambiguous or ungrounded retrieval. Measure the cost and harm of the rejected lookups."""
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
from value_vicinity import (INDEX,ROOM,load as extensions,RULES,ORIGINAL,OLDER as BUFFER,
   NAME as METAR,TFX)
from value_outreach import FILE,CASES,PLAN,plans_ as enquiries,VERSUS
from value_pagefit import (reading as existing,mark as fitted,block,rolling,old_state,before,
    HORIZONS,TRACK,CLIP as CLAMP)
from value_pageledger import revised,score,LOG
from value_sensors import merge
import value_vicinity,value_pagefit,value_pageledger,value_outreach
import value_sensors
from value_data import fixed
from collections import OrderedDict
from hashlib import sha256
import re
from value_vicinity_read import extra,full,dossier
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_voices import signature,words
from value_outreach import POINTS
import value_vicinity_read,value_precursor,value_voices
from value_leadbank import ROOT,LIST,menu,descriptive,resolved,QUESTIONS,TAKE
from value_reportcheck import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,
    write,request,w,VETO,FINISH,clean,MODEL_CACHE,opinion)
import value_relay,value_reportcheck,value_leadbank
from value_leadjudge import BODY as JUDGED,verdict,EXACT,RELATED,ANY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin as reference
from value_purchases import weights,ENOUGH
from value_pagebid import credits,worth,deliver,SCORE,SKILL,VERSIONS
import value_leadjudge,value_pagebid,value_purchases,value_firmness
from value_leadpolicy import (history_ as lessons,MARK as PAYMENT,NEW,OLD,GAP,BLANK,QUOTE,
    TRIAL as PRIOR_TRIAL,estimate as automated,candidate as place,perform as automatic_return,AUTO)
from value_recipe import verify as decode
from value_leadbank import order as rank
from itertools import permutations
import value_leadpolicy
from value_leadcourse import (STUDY,PATH,THEMES,WORDS,split,plan,pools,suggestions,MODES,BASIC,
    CONTROL,LEARN,FALSE,PHRASING,SECTIONS,name_item)
import value_leadcourse
from value_leadindex import PROOF,lookup,PAIR,PREFIX,OTHER,BUDGET
import value_leadindex
from value_leadgrade import (TRIAL as COURSE,scores as estimate,plan_choice as formulate,
    bill as prior_bill,STAGE,PAIRED,MERGED,DEFAULT,PRE,REVIEW,PREDICTORS)
import value_leadgrade
from value_leadguard import BODY as CONTRACTS,results as compatibility,ACTIONS
import value_leadguard

TRIAL='leadproof'
HOME=PATH/'compatible'
AGENT='agreed'
THIN='single'
LEX='overlap'
TIMER='no_late'
RELAX='generous'
JUDGE='verifier'
EXACT_ONLY='explicit'
GROUPS=(AGENT,LEX,TIMER,RELAX,JUDGE)
LEVELS=(PRIMARY,INCUMBENT,PRIOR)
LABELS=('accepted','weaktoken','time','different','uncertain')
LIMIT_WORDS=set('following future development volatility change up down variable area hour hours minute minutes min mins day days last first current '
                 'previous opening close price changes shift session momentum market news early release point '
                 'update outlook forecast report monitor indicator conditions latest signal'.split())


def common(record):
    return bool(record['identifiers']or any(len(w)>2 and w.isalpha()and w not in LIMIT_WORDS for w in record['matches']))


def check(status,hit,gate):
    shared=common(hit)
    if gate==AGENT:return shared and status==ACTIONS[0]
    if gate==JUDGE:return status==ACTIONS[0]
    if gate==LEX:return shared
    if gate==TIMER:return status!=ACTIONS[1]
    if gate==RELAX:return shared and status in (ACTIONS[0],ACTIONS[-1])
    raise ValueError(gate)


def search(t,d,gate):
    if d['m']==0:return d
    stats=compatibility()[t]
    words_=[]
    for q,row in zip(d['words'],stats,strict=True):
        hits=[item for item in q['found']if check(row[item['index']],item,gate)]
        words_.append(q|dict(found=hits))
    return d|dict(words=words_)


def audit():
    start=monotonic();dest=HOME/'status.json'
    spec=dict(source=sha(Path(__file__)),judge=sha(CONTRACTS),parent=sha(snapshot(COURSE,CLOSE)),seed=SEED)
    if dest.exists():
        assert read(dest)['spec']==spec
        return
    tot=Counter();rows=[]
    for t in TASKS:
        labels,q=prior_bill(t,CLOSE)
        j=labels.index(DEFAULT)
        counts=defaultdict(Counter)
        by_group=compatibility()[t];requests=lookup()[t]
        z=result(COURSE,t,CLOSE);k=z['p'].shape[-1];a=pick(z,PRIMARY);b=pick(z,DEFAULT)
        x=vote(a['pred'],k);y=vote(b['pred'],k)
        # Descriptive diagnosis only on this calibration cohort. The gate has no access to counts or outcomes.
        truth=training(t)[z['ix']]
        for i,(u,v)in enumerate(zip(q['query'][j],q['index'][j],strict=True)):
            if v<0:continue
            assert u>=0
            h=next(r for r in requests[u]['found']if r['index']==v)
            reason=by_group[u][v]
            if reason==ACTIONS[0]:reason='accepted'if common(h)else 'weaktoken'
            a_=counts[(u,v,reason)]
            tot[reason]+=1
            a_['n']+=1
            a_['responses']+=int(q['observed'][j,i]);a_['accepted']+=int(q['adopt'][j,i])
            a_['fixes']+=int(x[i]!=truth[i]and y[i]==truth[i])
            a_['harms']+=int(x[i]==truth[i]and y[i]!=truth[i])
        for (u,v,reason),stats in counts.items():
            rows.append(dict(task=t,query_id=int(u),record_id=int(v),text=requests[u]['text'],reason=reason,
                      provider=menu(t)[v]['issuer'],title=menu(t)[v]['title'],**stats))
    print('nominal answers',dict(tot))
    publish(dest,dict(spec=spec,counts=dict(tot),sheet=table(dest.with_suffix('.csv'),rows),
             utc=utc(),seconds=monotonic()-start))


def comparisons():
    yield AGENT,LEARN,PHRASING[1],{}
    for scope in GROUPS[1:]:yield scope,LEARN,PHRASING[1],dict(gate=scope)
    for k in (BASIC,CONTROL,LEARN,FALSE):
        for v in PHRASING:
            if k==LEARN and v==PHRASING[1]:continue
            yield k+'_'+v,k,v,{}
    yield 'paid',AUTO,PHRASING[0],dict(pay=True)
    yield 'prior_only',LEARN,PHRASING[1],dict(est=PRE)
    yield 'stable',LEARN,PHRASING[1],dict(est=MERGED)
    yield 'dual',LEARN,PAIRED,{}
    yield 'commit',LEARN,PHRASING[1],dict(commit=True)
    yield 'force',LEARN,PHRASING[1],dict(force=True)
    for k in (OLD,GAP,BLANK):yield k,LEARN,PHRASING[1],dict(kind=k)


def setting(s):
    return dict(source=sha(Path(__file__)),version=sha(PROOF),pre=sha(CONTRACTS),parent=sha(snapshot(COURSE,s)),
           seed=SEED,seeds=list(SEEDS),actions=[list(x)for x in comparisons()],stage=s,
           rules=[sha(Path(m.__file__))for m in (value_leadguard,value_leadgrade,value_leadpolicy)])


def suite(t,s):
    tic=monotonic();arms={};audit_={}
    before=result(COURSE,t,s)
    for level in LEVELS:
        prefix=''if level==PRIMARY else level+'_'
        z=reference(t,s,level);arms[level]=absent(z)
        d=estimate(t,z);lists={gate:search(t,d,gate)for gate in GROUPS}
        for x in (DEFAULT,AUTO,PREFIX):arms[prefix+x]=pick(before,prefix+x)
        main=None
        for k,m,v,q in comparisons():
            locked=q.get('pay',False)
            act=formulate(lists[q.get('gate',AGENT)],m,v,q.get('est',STAGE),BUDGET,q.get('force',False),
                          main['pay']if locked else None)
            output,info=automatic_return(t,s,z,d,act,main['adopt']if 'kind'in q else None,
                       q.get('commit',False),q.get('kind',NEW),locked)
            if main is None:main=info
            if 'kind'in q:
                for a in ('index','query','pay','adopt'):np.testing.assert_equal(info[a],main[a])
            if k==BLANK:np.testing.assert_equal(z['p'],output['p'])
            arms[prefix+k]=output;audit_[prefix+k]=info
    path=HOME/s/(t+'.npz');receipt=path.with_suffix('.json')
    packed={k:np.stack([v[k]for v in audit_.values()])for k in next(iter(audit_.values()))}
    m=dict(spec=setting(s),hash=save_npz(path,**packed),names=list(audit_))
    if not receipt.exists():publish(receipt,m)
    else:assert read(receipt)==m
    print(utc(),t,len(arms),round(monotonic()-tic,1),flush=True)
    return arms


if __name__=='__main__':
    opt=ArgumentParser();opt.add_argument('stage',choices=PHASES)
    s=opt.parse_args().stage
    freeze(TRIAL,s,setting(s),suite,False)
    if s==CLOSE:review_calibration(TRIAL);audit()

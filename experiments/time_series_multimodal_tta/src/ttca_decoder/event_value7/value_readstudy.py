"""Forward answer policy test. Compare both evidence access and paid actions, conditional on the same prior."""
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
from value_byline import HOME as SHELF
from value_bench import (GRADED,key_,codes,ratings,READINGS,VARS,reports,retrieved,AUTO,PROPOSALS,
              cfg as reader)
from value_repoll import benchmark,INCUMBENTS
from value_backcast import delivery,moved
from scipy.special import softmax
import value_bench,value_finder,value_repoll
from value_readback import (PATH,PHASES,SMOOTH,MIN_OLD,MAIN,WAYS,PROBES,channels,
             organize,prior_values,coordinates,effect,propose,tag,get)
from value_check import brier
from value_assimilate import limit
import value_readback
from value_readbid import (EARLIER,BODY,TITLE,HOME,SCORE,NONE,RADIUS,CROSS,FLOOR,AIMS,NEIGHBORS,
   PREFERENCE,PROMPT,REPLY,PANEL,utility,reply,distance,contexts,compare,payoffs,records_,past,rate,measure,estimate,
   order,retain,plan,use,note as feedback)
import value_readbid

TRIAL='readstudy'
METHOD='agent'
STANDARD='routine'
REFERENCE='strict'
OWN='exact'
COST='dates'
DECISIONS=HOME/'ledger'


def cases():
    yield METHOD,{}
    yield 'auto',dict(arms=AUTO)
    yield 'combined',dict(arms=VARS)
    yield 'learned_header',dict(v=TITLE)
    yield 'same_header',dict(v=TITLE,match=OWN)
    yield 'retain_all',dict(post='none',match=OWN)
    yield 'never_retain',dict(post='all',match=OWN)
    yield 'search_all',dict(trigger=False)
    yield 'force_both',dict(trigger=False,post='all')
    yield 'auto_open',dict(arms=AUTO,trigger=False,post='all')
    yield 'auto_dates',dict(arms=AUTO,match=COST)
    yield 'same_prior',dict(control='past',match=OWN)
    for a in VARS:
        yield a,dict(arms=(a,))
        yield a+'_open',dict(arms=(a,),post='all',trigger=False)
        yield a+'_dates',dict(arms=(a,),match=COST)
    for k in WAYS:
        if k!=MAIN:yield 'value_'+k,dict(key=k+'_now')
    for metric in AIMS:
        if metric!=SCORE:yield 'reward_'+metric,dict(aim=metric)
    for rule in NEIGHBORS:
        if rule!=PREFERENCE:yield 'state_'+rule,dict(scope=rule)
    for method in ('response','always_alike'):yield 'keep_'+method,dict(post=method)
    for role in ('strict','global','calendar'):
        yield role+'_agent',dict(base=role)
        yield role+'_auto',dict(base=role,arms=AUTO)
        yield role+'_header',dict(base=role,v=TITLE)
    yield 'query_only',dict(arms=AUTO[:1],trigger=False,post='all',key='signed_now')


def policy(t,s,arms=PROPOSALS,v=BODY,key=MAIN+'_now',base=STANDARD,scope=PREFERENCE,aim=SCORE,
           post=REPLY,control='now',trigger=True,match=None,parent=None):
    z=benchmark(t,s,base)
    if t not in informative():return absent(z)
    r=past(t,s,v,key)
    idx,w=plan(z,r,arms,scope,aim,trigger if not match else False)
    if match==OWN:idx=parent['request'][0].copy()
    if match==COST:idx=np.where(parent['request'][0]>=0,idx,-1)
    d=get(t,s,v)
    act=use(z,d,r,(idx,w),key,post,aim,control)
    if match==OWN:
        assert np.array_equal(parent['request'],act['request'])
        assert np.array_equal(parent['observed'],act['observed'])
    return act


def suite(t,s):
    out={v:absent(benchmark(t,s,v))for v in INCUMBENTS}
    for a,config in cases():
        assert a not in out
        out[a]=policy(t,s,parent=out.get(METHOD),**config)
    for k in ('p','pred'):
        np.testing.assert_equal(out['routine'][k],out['retain_all'][k])
    return out


def description(s):
    return dict(script=sha(Path(__file__)),policy=sha(Path(value_readbid.__file__)),
         decision=[[a,{k:list(v)if isinstance(v,tuple)else v for k,v in d.items()}]for a,d in cases()],automatic=list(AUTO),proposals=list(PROPOSALS),
         test=METHOD,stage=s,fit=[sha(feedback(s,v))for v in READINGS],records=[sha(tag(s,v))for v in READINGS],
         fixed=[sha(snapshot(n,s))for n in sorted(set(n for n,a in INCUMBENTS.values()))],
         seed=SEED,seeds=list(SEEDS),base=sha(Path(value_repoll.__file__)))


def audit(s):
    f=DECISIONS/(s+'.json');signature=sha(snapshot(TRIAL,s))
    if f.exists():
        m=read(f);assert m['signature']==signature and sha(f.with_suffix('.csv'))==m['hash']
        return
    rows=[]
    for t in sorted(informative()):
        x=result(TRIAL,t,s)
        n=len(x['ids']);at=np.arange(n)
        for a,defs in cases():
            d=get(t,s,defs.get('v',BODY))
            values=pick(x,a)
            idx=values['request'][0]
            req=idx>=0;seen=values['observed'][0]
            active=(values['step']>0.).any(0)
            assert not np.any(active&~seen)
            rows.append(dict(task=t,arm=a,n=n,not_chosen=int((~values['asked'][0]).sum()),
                nonquery=int((values['asked'][0]&~req).sum()),requests=int(req.sum()),
                missed=int((req&~seen).sum()),retained=int((seen&~active).sum()),adopted=int(active.sum()),
                hits=int(seen.sum()),document_units=int(d['cost'][at[seen],idx[seen]].sum()),
                **{'count_'+q:int((idx==j).sum())for j,q in enumerate(VARS)}))
    publish(f,dict(signature=signature,hash=table(f.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES[1:]);s=p.parse_args().stage
    freeze(TRIAL,s,description(s),suite,False)
    audit(s)
    if s=='cal':review_calibration(TRIAL)

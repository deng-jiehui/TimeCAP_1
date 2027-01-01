"""Hold queries, budget, and sign permission fixed while limiting the scope of the answer."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_turnquery import (span,qualifier,file as matchfile,links,MODES)
from value_subevent import (mark as rights,verify,evidence as restricted,MODES as SUB,PRIOR,KEYS,outcomes,channel,transfer)
from value_turntrade import (TRIAL as parent,directory,apply,rank_options,plan,DEFAULT,RULE,READ,SOURCE)
import value_subevent,value_turntrade

TRIAL='subcontrast'
REFERENCES=('agent','statistical','target','force','always','regret','novice','scrambled','experience')
READERS=(*SUB,'direct')


@lru_cache(64)
def responses(t,s,style,old=0):return restricted(t,s,style,old)


def test(t,s,r,style,post=READ,old=0,mask=False):
    z,d=load(t,s)
    if t not in eligible():return absent(z)
    idx=r['request'][0];observed=r['observed'][0]
    a=prices(t,s,BASIC)[0]
    delta,ok=responses(t,s,style,old)
    out=apply(z,r['asked'][0],idx,delta,ok,a,post,mask)
    if not old:
        assert not np.any(out['observed'][0]&~observed)
    return out


def suite(t,s):
    z,d=load(t,s);out=dict(routine=absent(z))
    source=result(parent,t,s)
    for arm in REFERENCES:
        base=pick(source,arm)
        post='all'if arm=='always'else READ
        for name in READERS:
            item=test(t,s,base,name,post)
            if name=='direct':
                for k in base:np.testing.assert_array_equal(base[k],item[k])
            out[arm+'_'+name]=item
    a=pick(source,'agent')
    for r in ('all','guard'):
        out['agent_'+r]=test(t,s,a,PRIOR,r)
    out['previous']=test(t,s,a,PRIOR,old=1)
    out['blind']=test(t,s,a,PRIOR,mask=True)
    for item in out.values():strict(z,item)
    return out


def evaluate(s):
    spec=dict(code=sha(Path(__file__)),parent=sha(snapshot(parent,s)),issue=sha(rights(s)),stage=s,
         match=sha(matchfile(s)),ledger=sha(ledger(s)),seed=SEED,seeds=list(SEEDS),modes=list(READERS),
         helpers=[sha(Path(m.__file__))for m in (value_subevent,value_turntrade)])
    freeze(TRIAL,s,spec,suite,False)
    if s=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);evaluate(p.parse_args().stage)

"""Disentangle added material from rescheduling, while keeping previously paid clocks fixed."""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_caucus import (OFFICE,PLAN,PREFIX,NUM,DRAWS,REPORTS,TEMPER,support,statistics,
        sort_value,one_per,term,chances,key,pairs,raw,requests)
from value_voices import (RESOLVED,answers,OTHER,GROUPS,MIXED,DENSE,FILTER)
import value_caucus,value_voices

from value_convene import (CONFIG,WRITER,TRAIN,DIRECT,FITTED,AUTO,WRITTEN,BUDGET,MAXPATH,STRICT,
        STYLES,SPECIAL,PATHS,BETA,parameters,schedule,proposals)
import value_convene

from value_assembly import (FOLDER,STYLE,RATES,COST,ROLES,PAY,PRIMARY,MINIMUM,READERS,SIDES,SCALE,settled,
    fit,clip,response,model,project,prediction,offer,choice,possible,describe,observe,evidence,fee,
    select,authorize,delta)
import value_assembly

from value_plenary import (TRIAL as MEETING,POST,READER,GATES,NORMAL,AUTOSEL,GO,MARKET,
       match_cost,ordered,price,method,experiment)
import value_plenary

TRIAL='followups'
DIARY=FOLDER/TRIAL
ORDER=('first','second','third','first_two','last_two','full')
INSTRUMENT=('learned','keep','open','aligned')
LAYER='fresh'


def remove(ids,version):
    return dict(first=ids[:1],second=ids[1:2],third=ids[2:3],first_two=ids[:2],
                last_two=ids[1:],full=ids)[version]


@lru_cache(21)
def source(t,s):
    f=result(MEETING,t,s)
    return {k:pick(f,k)for k in ('agent','routine','calendar','one','post_open','equal_fresh','none')}


def path(t,s,role,policy,mode=WRITER,view='now'):
    z=base(t,s);n=len(z['ix']);k=z['p'].shape[-1];v=source(t,s)['agent']
    asked=v['asked'][0]
    ids=v['request'][0]
    used=np.zeros(n,bool)
    a=np.zeros((n,k));addresses=[]
    for i,j in pairs(t):
        rows=np.flatnonzero(ids==i*k+j)
        if len(rows)==0:continue
        prior=proposals(t,i,j,mode)
        queries=remove(prior,role)
        if not queries:continue
        d,seen=offer(t,s,queries,i,j,when=view)
        if policy=='keep':
            original=source(t,s)['agent']['step'][0]>0.
            d=np.where(original[:,None],d,0.)
        elif policy=='learned':
            d=delta(t,s,queries,i,j,READER,POST,view)[0]
        elif policy=='aligned':
            d=delta(t,s,queries,i,j,READER,'decision',view)[0]
        elif policy!='open':raise ValueError(policy)
        used[rows]=seen[rows].any(1)
        a[rows]=d[rows]
        addresses.append((rows,queries))
    # Metadata for omitted fields are still charged. These are within-paid-search interventions.
    return delivery(z,ids,asked,used,a),addresses


def treatments():
    for label in ORDER:
        for policy in INSTRUMENT:yield label+'_'+policy,dict(role=label,policy=policy)
    for name in ('first','first_two','full'):
        yield name+'_old',dict(role=name,policy='learned',view='past')


def suite(t,s):
    out=source(t,s).copy()
    for tag,spec in treatments():out[tag]=path(t,s,**spec)[0]
    for a,b in [('agent','full_learned'),('agent','full_keep'),('post_open','full_open')]:
        for k in ('pred','p'):np.testing.assert_array_equal(out[a][k],out[b][k])
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),source=sha(snapshot(MEETING,s)),plans=sha(CONFIG),stage=s,
           seeds=list(SEEDS),seed=SEED,policies=list(INSTRUMENT),fields=list(ORDER),
           helper=sha(Path(value_assembly.__file__)))


def audit(s):
    f=DIARY/s/'receipts.json';p=sha(snapshot(TRIAL,s))
    if f.exists():assert read(f)['inputs']==p;return
    assert s=='cal'
    rows=[]
    for t in TASKS:
        z=base(t,s);y=training(t)[z['ix']];k=z['p'].shape[-1]
        d=result(TRIAL,t,s);agent=pick(d,'agent')
        for v in ('calendar','first_open','first_learned','first_two_learned','agent','one'):
            pack=pick(d,v);good=vote(pack['pred'],k)==y
            for group in np.unique(agent['request'][0]):
                if group<0:continue
                take=agent['request'][0]==group
                a,b=divmod(int(group),k)
                q=proposals(t,a,b,WRITER)
                g=brier(z['p'],y)-brier(pack['p'],y)
                keep=vote(z['pred'],k)==y
                rows.append(dict(task=t,a=a,b=b,arm=v,n=int(take.sum()),gain=float(g[:,take].sum()/len(SEEDS)),
                         fixed=int((take&good&~keep).sum()),harmed=int((take&~good&keep).sum()),
                         words='; '.join(term(entries(t)[j])for j in q)))
    publish(f,dict(inputs=p,table=table(f.with_suffix('.csv'),rows),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,False)
    if s=='cal':audit(s);review_calibration(TRIAL)

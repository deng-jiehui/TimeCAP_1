"""Diagnose prior action reversals and period semantics. Never consult the later review block."""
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
from value_marketlink import (TARGET,OPEN,WORDS,OPTIONS,assigned,resolve,SYMBOL)
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
import value_marketlink,value_livebid

from value_measurement import (stamp as orders_done,assigned_orders,base,source,PLAN,CLOUD,MODE,OPTIONAL,
       GENERATED,SAME,BASE as RANK,POOL,FLAT,EARLIER,NEW,FUND,CONTRACT,PRIORITY,SUBJECT_ONLY,REWRITE_ONLY,
       AFFIRMATIVE,AGGREGATE,MEASURE,SHARED,choices,rank)
import value_measurement
from value_waiter import (gather,previous,readout,replay,invoice,CHARGE,SILENT,FORCED,LAGGED,PRIOR_QUERY)
import value_waiter
from value_reconsiderseq import (PATH,VIEW,CHOICE,MATCHED,LEARN,NOFEED,PERMUTE,NONE,GEN,INDIRECT,ORDERED,
         OFFERS,POSITION,alias,address,gains,records,answers)
import value_reconsiderseq
from value_renewseq import (BOTH,CYCLE,UNRESTRICTED,AUTO,CONTROL,EXACT,WITHHOLD,NO_HINT,
              board,lead,first,TRIAL as SHORT,stamp as incomplete,purchase as prior_order)
import value_renewseq
from value_fullreply import (TRIAL as PAID_PRICED,stamp as full_stamp,purchase as renewed,parsed)
from value_cardsheet import (load as sheets,MARK as BULLETINS,WORDS,GUIDANCE,WEATHER,PUBLIC,QUOTE,VX,SPC)
import value_cardsheet,value_fullreply

ROOT=AREA_/'questions'
PROOF=ROOT/'calibration_issues.json'
KEYS=('pop','snow','ice','liquid','temp')
MEASURES=('current','rain_proxy','other_type','dominant_type','chance','temperature','shift','bin')
EMPTY={k:''for k in MEASURES}
HOUR=3600


def evidence(d,i,features):
    if d['key'][0]!=GUIDANCE or not d['time'][i]:return EMPTY
    col=d['fields']
    x=d['x'][i]
    p,s,f,l,v=[x[:,col.index(k)]for k in KEYS]
    if not np.isfinite(p).any():return EMPTY
    j=int(np.nanargmax(p))
    if not np.isfinite([s[j],f[j],l[j]]).all():return EMPTY
    comp=(s+f).clip(0.,1.)
    return dict(current=round(float(np.nanmax(p)),5),
          rain_proxy=round(float(np.nanmax(p*(1.-comp))),5),other_type=round(float(np.nanmax(p*comp)),5),
          dominant_type=int(l[j]),chance=round(float(comp[j]),5),
          temperature=float(v[j])if np.isfinite(v[j])else '',shift=features,bin=j)


def calibration(t):
    s=CLOSE;z=state(t,s)
    d=result(PAID_PRICED,t,s)
    anchor=pick(d,CLOUD)
    y=training(t)[z['ix']]
    details=catalogue(t)[0]
    count=anchor['p'].shape[-1]
    before=vote(anchor['pred'],count)
    arr=[]
    for rule in (LEARN,NOFEED,PERMUTE,NONE,AUTO,CONTROL,EXACT):
        item=pick(d,CLOUD+'_'+rule)
        q=item['request'][0];after=vote(item['pred'],count)
        for i in np.flatnonzero(q>=0):
            m=details[q[i]]
            fields=EMPTY
            shift=(int(z['start'][i])-int(z['times'][i]))//HOUR
            if m['family']==PREVIOUS:fields=evidence(sheets(t)[m['product']],z['ix'][i],shift)
            a=int(before[i]);b=int(after[i]);outcome=int(y[i])
            arr.append(dict(task=t,index=int(i),date=str(z['dates'][i]),policy=rule,
                    request=int(q[i]),query=alias(m),service=m['service'],received=bool(item['observed'][0,i]),
                    adopted=bool((item['step'][:,i]>0).any()),changed=bool((item['pred'][:,i]!=anchor['pred'][:,i]).any()),
                    old=a,new=b,outcome=outcome,repair=(b==outcome and a!=b),harm=(a==outcome and a!=b),**fields))
    return arr


def settled(t):
    if t not in informative():return []
    # Treat all locations and the two periods alike. Count a decision once even if several stations agree.
    z=joined(t);q=prices(t);meta=catalogue(t)[0];rows=[]
    for s in (0,1):
        ix=np.where(q['block']==s)[0]
        for j,m in enumerate(meta):
            if m['service']!=GUIDANCE or m['field']!='pop'or m['summary']!='maximum':continue
            sheet=sheets(t)[m['product']]
            for i in ix:
                k=q['index'][i];aid=z['ix'][k]
                content=evidence(sheet,aid,(int(z['start'][k])-int(z['times'][k]))//HOUR)
                if content['current']=='':continue
                a=int(vote(z['pred'][:,k:k+1],q['p'].shape[1])[0])
                p=moved(z['p'][:,k:k+1],q['delta'][i,j,None])
                b=int(vote((z['off'][:,k:k+1]+z['slope'][:,k:k+1]*p).argmax(-1),p.shape[-1])[0])
                y=int(q['truth'][i])
                rows.append(dict(task=t,block=s,i=int(i),field=j,query=alias(m),
                    before=a,after=b,outcome=y,fixed=int(a!=y and b==y),hurt=int(b!=y and a==y),
                    delta_brier=float(q['brier'][i,j]),**content))
    return rows


def example(r):
    if r['current']=='':return 'untyped'
    if r['shift']!=0:return 'different_period'
    return 'incompatible_type'if r['dominant_type']==0 else 'matching_type'


def summarize(rows):
    for k in ('untyped','different_period','incompatible_type','matching_type'):
        g=[r for r in rows if r['policy']==LEARN and example(r)==k]
        print(k,len(g),sum(r['repair']for r in g),sum(r['harm']for r in g))


def history(rows):
    summary=[]
    # Outcomes and repairs by timestamp, and separate rates over correlated station proposals.
    for t in TASKS:
        for s in (0,1):
            for group in ('different_period','incompatible_type','matching_type'):
                d=[r for r in rows if r['task']==t and r['block']==s and example(r)==group]
                if not d:continue
                vals={r['i']:r['outcome']for r in d}
                fixes={r['i']for r in d if r['fixed']}
                hurts={r['i']for r in d if r['hurt']}
                summary.append(dict(task=t,segment=s,group=group,count=len(d),ids=len(vals),rain=int(sum(vals.values())),
                     fixed=len(fixes),hurt=len(hurts),brier_total=float(sum(r['delta_brier']for r in d))))
    return summary


def audit():
    cfg=dict(code=sha(Path(__file__)),orders=sha(full_stamp(CLOSE)),history=sha(PAID),
        registry=sha(BULLETINS),trial=sha(snapshot(PAID_PRICED,CLOSE)),seed=SEED,seeds=list(SEEDS))
    if PROOF.exists():assert read(PROOF)['spec']==cfg;return
    tic=monotonic()
    rows=[r for t in TASKS for r in calibration(t)]
    early=[r for t in TASKS for r in settled(t)]
    files={k:table(ROOT/(k+'.csv'),a)for k,a in [('issued',rows),('historical',early),('audit',history(early))]}
    summarize(rows)
    publish(PROOF,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();audit()

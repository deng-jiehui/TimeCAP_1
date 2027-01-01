"""Matched origin interventions on the query, the field, the estimator, or the decision to accept a return."""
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
from value_mandate import (PATH,AUTOMATIC,COSTS,units,index,overlap,matching,catalog,query,
       rank_,assign,nominate,automatic,choice,median)
import value_mandate

TRIAL='underwrite'
ARM='agent'
STANDING='routine'
CUT='proper'
ALLOW='all'
SCREEN='net'
METRIC='current'
OTHERS=('strict','calendar')
WEIGHTS=(.5,1.5)
HISTORY='previous'
EXPLAINED='median'
HIDDEN='hidden'


def groups():
    yield ARM,{}
    yield 'without_scores',dict(v=CONTROL)
    yield 'displaced',dict(v=SHUFFLE)
    yield 'auto',dict(v=AUTOMATIC)
    for budget in ('issuer','any','fee','field'):
        yield 'auto_'+budget,dict(v=AUTOMATIC,budget=budget)
    yield 'auto_earlier',dict(v=AUTOMATIC,metric='first')
    for flag in EVIDENCE[1:-1]:
        yield 'agent_'+flag,dict(metric=flag)
        if flag!='first':yield 'auto_'+flag,dict(v=AUTOMATIC,metric=flag)
    yield 'match_only',dict(rating='match')
    yield 'topic_only',dict(mode='issuer',rating='price')
    yield 'expanded',dict(mode='relaxed')
    yield 'loose',dict(mode='loose')
    yield 'adopt_all',dict(gate=ALLOW)
    yield 'decisions',dict(gate=SCREEN)
    yield 'auto_adopt_all',dict(v=AUTOMATIC,gate=ALLOW)
    yield 'auto_decisions',dict(v=AUTOMATIC,gate=SCREEN)
    for field in (HISTORY,EXPLAINED,HIDDEN,'reverse'):
        yield field,dict(response=field)
        yield 'auto_'+field,dict(v=AUTOMATIC,response=field)
    for h in WEIGHTS:
        yield 'scale_'+str(h),dict(scale=h)
        yield 'automatic_scale_'+str(h),dict(scale=h,v=AUTOMATIC)
    for mode in TYPES:
        if mode!=ACTIVE:
            yield 'reader_'+mode,dict(transfer=mode)
            yield 'learn_'+mode,dict(method=mode)
            yield 'auto_learn_'+mode,dict(v=AUTOMATIC,method=mode)
    for prior in OTHERS:
        for v in (LEARNED,AUTOMATIC):
            yield prior+'_'+v,dict(v=v,inc=prior)
        yield prior+'_masked',dict(inc=prior,response=EXPLAINED)


def allow(x,j,a,step,gate):
    if gate==ALLOW:return np.ones(len(j),bool)
    def byname(tag):return np.where(step>0.,x[tag+'_for'][j,a],x[tag+'_against'][j,a])
    proper=byname('gain')>FLOOR
    if gate==CUT:return proper
    assert gate==SCREEN
    return proper&(byname('correct')>byname('harm'))


@lru_cache(500)
def proposal(t,s,v=LEARNED,method=ACTIVE,metric=BASE,mode='full',rating='joint',budget='open'):
    js,status=choice(t,s,v,method,metric,mode,rating,budget)
    assert np.array_equal(js>=0,status=='selected')
    return js,status


def apply(t,s,gate=CUT,response=METRIC,inc=STANDING,scale=1.,transfer=None,**request_):
    z=benchmark(t,s,inc)
    if t not in informative():return absent(z)
    proposed,status=proposal(t,s,**request_)
    method=transfer or request_.get('method',ACTIVE)
    q=memory(t,method)
    d=open_(t,s);a=draft(t,s);j=np.maximum(0,proposed)
    chosen=proposed>=0
    assert not np.any(chosen&(a<0))
    a=np.maximum(a,0);ix=np.arange(len(j))
    seen=chosen&d['visible'][ix,j]
    active=seen.copy()
    if response==EXPLAINED:delta=median(t,s)[ix,j,a]
    elif response==HISTORY:delta=d[method+'_older'][ix,j,a]
    else:
        delta=d[method+'_fresh'][ix,j,a]
        if response==HIDDEN:delta=np.zeros_like(delta)
        elif response=='reverse':delta=-delta
        else:assert response==METRIC
    use=active&allow(q,j,a,delta,gate)
    step=np.where(use,delta*scale,0.)
    p=move(z['p'],a[None,:],step[None,:])
    def broad(u):return np.broadcast_to(u,z['pred'].shape).copy()
    # Search issuances that failed compatibility are paid lookups with no report, never valid evidence.
    purchase=chosen|(status=='unmatched')|(status=='unprofitable')
    requested=np.where(chosen,j,np.where(purchase,d['visible'].shape[1],-1))
    item=dict(p=p,pred=posterior(z,p),asked=broad(status!='declined'),observed=broad(seen),
          request=broad(requested),step=np.max(abs(p-z['p']),axis=-1))
    strict(z,item)
    return item


def suite(t,s):
    out={key:absent(benchmark(t,s,key))for key in INCUMBENTS}
    for arm,r in groups():
        assert arm not in out
        out[arm]=apply(t,s,**r)
    for k in ('p','pred'):np.testing.assert_equal(out[STANDING][k],out[HIDDEN][k])
    return out


def description(s):
    return dict(code=sha(Path(__file__)),stage=s,method=ARM,archive=sha(seal(s)),
        writers=[sha(field(s,v))for v in WRITERS],estimators=sha(seal(EARLIER)),
        experiments=[[k,r]for k,r in groups()],seeds=list(SEEDS),seed=SEED,
        helpers=[sha(Path(m.__file__))for m in (value_mandate,value_pledge,value_crossings,value_repoll)],
        references=[sha(snapshot(key,s))for key in sorted({k for k,a in INCUMBENTS.values()})])


def audit(s):
    f=PATH/s/'actions.json';tic=monotonic()
    source=sha(snapshot(TRIAL,s))
    if f.exists():
        r=read(f)
        assert r['source']==source and r['table']==sha(f.with_suffix('.csv'))and r['queries']==sha(f.with_name('checked.csv'))
        return
    summary=[];traces=[]
    for t in sorted(informative()):
        archive=result(TRIAL,t,s);n=len(archive['ids']);rows,_=catalog(t)
        assert rows==load(t,s)[0]
        for arm,r in groups():
            key={k:v for k,v in r.items()if k in ('v','method','metric','mode','rating','budget')}
            a,status=proposal(t,s,**key)
            predictions=pick(archive,arm)
            sent=predictions['request'][0]>=0
            received=predictions['observed'][0]
            active=(predictions['step']>0.).any(0)
            fee=np.array([rows[j]['expense']if j>=0 else 0 for j in a])
            ct=Counter(status.tolist())
            summary.append(dict(task=t,arm=arm,n=n,planned=int((draft(t,s)>=0).sum()),
                 stop=ct['stop'],invalid=ct['invalid'],requests=int(sent.sum()),
                 mismatch=ct['unmatched'],unprofitable=ct['unprofitable'],selected=ct['selected'],
                 absent=int(np.sum((a>=0)&~received)),hits=int(received.sum()),
                 retained=int((received&~active).sum()),applied=int(active.sum()),
                 reserved_units=int(fee.sum()),returned_units=int(fee[received].sum())))
            if arm in (ARM,'without_scores','displaced','auto','auto_fee','loose','topic_only','match_only'):
                actor=r.get('v',LEARNED)
                for i in range(n):
                    if draft(t,s)[i]<0:continue
                    prompt=decisions(s,actor)[t][i]if actor in WRITERS else (AUTOMATIC,'','')
                    resolved=rows[a[i]]if a[i]>=0 else None
                    traces.append(dict(arm=arm,task=t,id=archive['ids'][i],axis=draft(t,s)[i],
                         mode=prompt[0],topic=prompt[1],terms=prompt[2],status=status[i],
                         source=label(resolved)if resolved else '',j=a[i],cost=fee[i],delivered=int(received[i]),
                         used=int(active[i])))
        base=proposal(t,s)[0];matched=proposal(t,s,v=AUTOMATIC,budget='fee')[0]
        assert np.array_equal(base>=0,matched>=0)
        assert all(rows[j]['expense']==rows[k]['expense']for j,k in zip(base,matched)if j>=0)
    publish(f,dict(source=source,table=table(f.with_suffix('.csv'),summary),queries=table(f.with_name('checked.csv'),traces),
                 utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('s',choices=(SECOND,HOLDOUT));s=p.parse_args().s
    freeze(TRIAL,s,description(s),suite,False)
    audit(s)
    if s==SECOND:review_calibration(TRIAL)

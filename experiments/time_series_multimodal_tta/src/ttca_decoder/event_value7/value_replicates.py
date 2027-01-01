"""Construct prospective replicas by release metadata only and estimate cross-source transfer."""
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
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_sensors import PORT
from value_earmarks import labels
from value_inspection import assess
from value_backcast import delivery
from value_stipulate import TRIAL as STRONG
from value_rebuttal import TRIAL as CHALLENGE
from value_witnesses import trends
from scipy.special import expit,logit
import value_earmarks,value_inspection,value_witnesses


HOME=PORT/'replication'
OVERALL='same quantity'
PARALLEL='same interval'
DURATION='same issuer'
LEVELS=(OVERALL,PARALLEL,DURATION)
TEXTS=(DESCRIPTOR,'publisher words')
MIN_COVERAGE=24
MIN_REPLICATES=2
REGULAR=8.
FLOOR=1.e-8
EVAL='fit'
HOLD='cal'
CUTOFF=('cal','review')


def structure(records,levels=LEVELS):
    """Identical term and reported kind; do not infer independent sensors from duplicate columns."""
    positions=defaultdict(list)
    for j,row in enumerate(records):
        full=(row['kind'],row['term'])
        for relation,label in [(OVERALL,''),(PARALLEL,row['axis']),(DURATION,row['issuer'])]:
            if relation in levels:positions[full+(relation,label)].append(j)
    seen=set()
    for (kind,name,rule,id_),js in positions.items():
        buckets=defaultdict(list)
        for j in js:
            r=records[j]
            buckets[r['issuer']if rule==PARALLEL else r['axis']if rule==DURATION else r['source']].append(j)
        if len(buckets)<MIN_REPLICATES:continue
        primary=tuple(sorted(min(t)for t in buckets.values()))
        if primary in seen:continue
        seen.add(primary)
        origins=[records[j]for j in primary]
        expense=sum(int(r['expense'])for r in origins)
        names=sorted({r['issuer']for r in origins})
        axes=sorted({r['axis']for r in origins})
        yield dict(kind=kind,name=name,group=rule,reference=id_,columns=list(primary),
                 issuers=names,axes=axes,views=[r['source']for r in origins],bill=expense)


def pool(x,valid,assignments):
    """Pointwise mean of labels' conditional innovations, equally weighted *within* one request."""
    fields=[];counts=[];sums=[]
    for cohort in assignments:
        a=np.asarray(cohort['columns'])
        mask=valid[:,a]
        q=np.where(mask,x[:,a],0.)
        count=mask.sum(1)
        total=q.sum(1)
        y=np.divide(total,count,out=np.zeros_like(total),where=count>0)
        fields.append(y);counts.append(count);sums.append(np.sign(q).sum(1))
    return np.column_stack(fields),np.column_stack(counts),np.column_stack(sums)


def signal_(h,pair,phase):
    true,g,expected=signal(h['p'],h['y'])
    x,avail,_=pair
    score=x[phase].T@true[phase]
    information=(x[phase]**2).T@g[phase]
    amount=(avail[phase]>0).sum(0)
    coef=score/(information+REGULAR)
    stat=score/np.sqrt(information+REGULAR)
    return dict(gradient=score,curvature=information,gain=coef,test=stat,n=amount)


def events(t,s,space=MEAN):
    rows,d=load(t,s)
    h,z=history(t,s)
    assert np.array_equal(h['ix'],d['at'])
    n=len(h['ix']);live=d['visible']
    groups=list(structure(rows))
    x,count,sign=pool(d[space],live,groups)
    before,was,_=pool(d['past'if space==MEAN else'previous_raw'],d['was'],groups)
    assert len(groups)and len(x)==n+len(z['ids'])
    enough=count>=MIN_REPLICATES
    spread=np.divide(sign,count,out=np.zeros_like(x),where=count>0)
    a=np.where(enough,x,0.);base_=(a[:n],enough[:n],spread[:n])
    total=signal_(h,base_,np.ones(n,bool))
    stages=[signal_(h,base_,d['era']==j)for j in np.unique(d['era'])]
    credit={k:np.stack([v[k]for v in stages])for k in total}
    out=dict(ix=z['ix'],ids=z['ids'],history=h['ix'],count=count,sign=sign,now=a,old=before,was=was,**total)
    for k,v in credit.items():out['by_'+k]=v
    return groups,out


def quality(t,s,groups,space=MEAN):
    """Transfer across origins and periods. A holder's own first-period answer cannot certify its transfer."""
    _,d=load(t,s)
    assert s in CUTOFF
    rise=d[space+'_by_score']
    n=d[space+'_by_n']
    robust=[];isolated=[];champ=[];pairs=[];index=[];unique=[];within=[]
    for r in groups:
        js=r['columns']
        a=np.asarray(js)
        strength=rise[:,a,:]
        ok=n[:,a]>=MIN_COVERAGE
        y=np.where(ok,strength,0.)
        # For a held-out observation (era i, view j), sign comes from other eras AND other views.
        other=y.sum((0,1))[None,None,:]-y.sum(0)[None,:,:]-y.sum(1)[:,None,:]+y
        transfer=y*np.sign(other)
        single=y*np.sign(y.sum(0)[None]-y)
        peer=y*np.sign(y.sum(1)[:,None,:]-y)
        nlive=np.maximum(1.,ok.sum(1))
        score=(transfer.sum(1)/nlive).min(0)
        hold=(single.sum(1)/nlive).min(0)
        self_=(peer.sum(1)/nlive).min(0)
        median=np.median(transfer,1).min(0)
        supporter=(transfer>0.).sum(1).min(0)
        # One representative is chosen from earlier rows by crossed transfer, before the search.
        best=np.argmax(transfer.min(0),0)
        best_score=transfer.min(0).max(0)
        robust.append(score);isolated.append(hold);within.append(self_);champ.append(median)
        pairs.append(supporter);index.append(a[best]);unique.append(best_score)
    return dict(between=np.stack(robust),across=np.stack(isolated),within=np.stack(within),
          median=np.stack(champ),same=np.stack(pairs),representative=np.stack(index),lead=np.stack(unique))


def forward(t,d):
    z=state(t,EVAL)
    assert z['end'].max()<limit(t,HOLD)
    assert np.array_equal(d['ix'],z['ix'])
    y=training(t)[z['ix']]
    p=z['p'].mean(0);m=len(d['history'])
    result_=defaultdict(list)
    for a in range(d['gain'].shape[1]):
        shifts=d['now'][m:]*d['gain'][None,:,a]
        q=move(p[:,None,:],a,shifts)
        stats_=assess(z,q,a,p,y,d['count'][m:]>=MIN_REPLICATES)
        for k,v in stats_.items():result_[k].append(v)
    return {'held_'+k:np.stack(v,axis=1)for k,v in result_.items()}


def stamp(s):return HOME/s/'complete.json'


def cfg(s):
    return dict(software=sha(Path(__file__)),stage=s,source=sha(indexed(s)),raw=sha(indexed(EVAL)),
        screen=sha(STAMP),support=MIN_COVERAGE,units=MIN_REPLICATES,reg=REGULAR,
        axes=list(LEVELS),seed=SEED,seeds=list(SEEDS),
        dependencies=[sha(Path(m.__file__))for m in (value_partition,value_inspection,value_assimilate)])


def build(s):
    f=stamp(s);tic=monotonic();config=cfg(s)
    if f.exists():
        for t in informative():material(t,s,MEAN)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        if t not in informative():continue
        p=f.parent/(t+'.json');q=p.with_suffix('.npz')
        if not p.exists():
            cols={}
            for kind in (MEAN,MARGINAL):
                meta,rec=events(t,s,kind)
                if s==HOLD:
                    earlier,d=events(t,EVAL,kind)
                    assert meta==earlier
                    rec.update(forward(t,d))
                else:
                    earlier,d=material(t,HOLD,kind)
                    assert meta==earlier
                    rec.update({k:v for k,v in d.items()if k.startswith('held_')})
                rec.update(quality(t,s,meta,kind))
                cols.update({kind+'_'+k:v for k,v in rec.items()})
            if not q.exists():save_npz(q,**cols)
            else:
                with np.load(q,allow_pickle=False)as src:
                    for k,v in cols.items():np.testing.assert_equal(src[k],v)
            publish(p,dict(config=config,meta=meta,file=sha(q),utc=utc()))
        r=read(p);assert r['config']==config and r['file']==sha(q)
        files[t]=sha(p)
        print(utc(),s,t,len(r['meta']),round(monotonic()-tic,2))
    publish(f,dict(config=config,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(32)
def material(t,s,space=MEAN):
    f=stamp(s);p=f.parent/(t+'.json');m=read(f);r=read(p);q=p.with_suffix('.npz')
    assert r['config']==m['config']==cfg(s)and sha(p)==m['files'][t]and r['file']==sha(q)
    with np.load(q,allow_pickle=False)as fd:d={k[len(space)+1:]:fd[k]for k in fd.files if k.startswith(space+'_')}
    z=state(t,s);np.testing.assert_equal(d['ids'],z['ids'])
    return r['meta'],d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=CUTOFF)
    for s in p.parse_args().stages:build(s)

"""Inspect actual search failure, publisher, count and protection of the starting probabilities."""
from value_issueorders import (SEED,SEEDS,TASKS,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,PHASES,CLOSE,TRAIN,
    CURRENT,CHANGE,CLOCK,NOW,DELAYED,DELAYS,LOTS,ISSUER,LANGUAGE,ALGORITHMS,AUTO,LOCK,MAIN,READY,
    SELECTABLE,ADMIT,OPEN,CONFIRM,ORIGINAL,RULES,FACT,HIDE,FLIP,UPDATED,BLIND,REVERSE,CUE,plan,prior,
    ASK,NEWEST,DENSE,CONDITIONAL,PORTFOLIO,SPECIALIST,STANDARD,MATCH,SAME,FORCED,BEGIN,REVISED,TRY,
    AUTOMATED,ASSIGNED,SHARED,REFERENCE,LANGUAGE_ONLY,UNMATCHED,CONSENSUS,REMOVED,ABLATED,PLAIN,
    ANALYSIS,OWNER,note,orders,menu)
from value_issuecredit import (context,current,select,match,automatic,offer,strict,absent,save_npz)
from value_trials import mark,freeze,result,pick,review_calibration
from value_pressreader import deliver
import value_issuecredit,value_issueorders,value_trials,value_pressreader

TRIAL='issuereader'
FOLDER=LOTS/'reports'
TIME='_time'
RELEASE='_open'
SLOW='_late'
VARIANTS=('',TIME,RELEASE,SLOW)
CHECKS=(PORTFOLIO,STANDARD,MATCH,SPECIALIST,SAME,FORCED,TRY,AUTOMATED)
SWAPS=((PORTFOLIO,MATCH),(SPECIALIST,SAME),*((SPECIALIST,k)for k in ABLATED))
PUBLIC=OWNER+'_'+ASSIGNED+'_'
PRIVATE=OWNER+'_'+SHARED+'_'
DIAGNOSE=((FACT,HIDE),(FACT,FLIP),(UPDATED,BLIND),(UPDATED,REVERSE),(MAIN,FACT+CUE),(MAIN,UPDATED))


def effects():
    def compare(*keys):return ','.join(PRIMARY+'_'+k for k in keys)
    out=[REFERENCE+','+PRIOR+','+PRIMARY+','+CLOUD+','+compare(STANDARD,MATCH,PORTFOLIO+TIME,PORTFOLIO+RELEASE,
             PLAIN,BEGIN,REVISED,FORCED),compare(SPECIALIST,SAME,STANDARD,SPECIALIST+TIME,SPECIALIST+RELEASE,
             TRY,*ABLATED),compare(SPECIALIST+SLOW,SAME+SLOW),compare(PORTFOLIO+SLOW,STANDARD+SLOW)+','+PRIMARY,
         compare(TRY,AUTOMATED)]
    out.extend(compare(PUBLIC+x,PUBLIC+y)for x,y in DIAGNOSE)
    return out


def identify(t,b,r,vectors):
    if r['arm']==ISSUER:
        mask=b['active']&(b['d']['identity']==r['issuer'])
        return select(b,np.zeros(len(mask)),mask)
    if r['arm']in AUTO:
        return automatic(b,vectors[r['section']])[r['arm']]
    item=plan()[t][r['key']][r['arm']]
    assert item['status']==READY and r['arm']in LANGUAGE
    return match(b,item,r['rule'])


def prepare(t,s,active,rows,h,m,design):
    if not active:return {}
    b=context(t,s,design);ledger={}
    np.testing.assert_array_equal(b['ix'],np.arange(len(b['ix'])))
    population=np.bincount(b['pos'],weights=b['active']*1.,minlength=len(b['ix']))
    for j in sorted(active):
        r=rows[j];idx=identify(t,b,r,h['vec'])
        total=np.where(idx>=0,np.r_[b['units'],0][idx],0)
        assert np.all((total>0)==(idx>=0))
        entry={'':offer(b,r['view'],idx,m['scale'])}
        if design==NOW:entry[TIME]=offer(b,CLOCK,idx,m['scale'])
        ledger[j]=dict(doc=idx,hit=idx>=0,spans=total,multi=population>1,view=r['view'],content=entry)
    return ledger


def assemble(z,q,ledger,kind):
    n=len(q);x=np.zeros_like(z['p'][0]);a=np.zeros((n,2))
    info=dict(doc=np.full(n,-1,int),hit=np.zeros(n,bool),spans=np.zeros(n,int),multi=np.zeros(n,bool),
              view=np.full(n,'',dtype='U16'))
    for j in np.unique(q[q>=0]):
        take=q==j;entry=ledger[j]
        for k in ('doc','hit','spans','multi'):info[k][take]=entry[k][take]
        info['view'][take]=entry['view']
        delta,alpha=entry['content'][TIME if kind==TIME else '']
        x[take]=delta[take];a[take]=alpha[take]
    if kind==RELEASE:a=np.ones_like(a)
    return info,deliver(z,q,info,x,a)


def check(x,y,u,v):
    # A phrase can be unanswerable on its assigned date, even when automatic retrieval succeeds.
    np.testing.assert_array_equal(x['asked'],y['asked'])
    for k in ('view','multi'):np.testing.assert_array_equal(u[k],v[k])
    same=u['doc']==v['doc']
    np.testing.assert_array_equal(x['p'][:,same],y['p'][:,same])
    np.testing.assert_array_equal(x['pred'][:,same],y['pred'][:,same])
    return dict(different=int((~same).sum()),replaced=int((~same&u['hit']&v['hit']).sum()),
              only_a=int((u['hit']&~v['hit']).sum()),only_b=int((v['hit']&~u['hit']).sum()),
              probabilities=int((x['p']!=y['p']).any((0,2)).sum()),decisions=int((x['pred']!=y['pred']).any(0).sum()))


def account(t,z,name,q,rows,info,out):
    hit=info['hit'];seen=q>=0
    assert np.all(~hit|seen)
    moved=(out['step']>0.).any(0);edited=(out['pred']!=z['pred']).any(0)
    assert np.all(~moved|hit) and np.all(~edited|moved)
    return dict(task=t,arm=name,n=len(q),requested=int(seen.sum()),hits=int(hit.sum()),
          authored=int(sum(rows[j]['arm']in LANGUAGE for j in q[seen])),
          revised=int(sum(rows[j]['arm']in (MAIN,UPDATED)for j in q[seen])),
          multiple=int(info['multi'].sum()),segments=int(info['spans'].sum()),
          skipped=int((~seen).sum()),missing=int((seen&~hit).sum()),held=int((hit&~moved).sum()),
          adjusted=int(moved.sum()),flips=int(edited.sum()))


def forecast(t,s):
    rows,m,h=menu(t);requests=orders(t,s)
    active={j for q in requests.values()for j in q if j>=0}
    ledgers={d:prepare(t,s,active,rows,h,m,d)for d in DELAYS}
    start=base(t,s,PRIMARY)
    outcomes={r:absent(base(t,s,r))for r in ROUTES}
    info={};reports=[];details=[];tracking={}
    for k,q in requests.items():
        for kind in VARIANTS if k in CHECKS else ('',):
            version=DELAYED if kind==SLOW else NOW
            record,out=assemble(start,q,ledgers[version],kind)
            name=PRIMARY+'_'+k+kind
            assert name not in outcomes
            outcomes[name]=out;info[k+kind]=record
            reports.append(account(t,start,k+kind,q,rows,record,out))
            if kind in ('',SLOW):
                for j in ('doc','spans','view','multi'):tracking[k+kind+'__'+j]=record[j]
    for l,r in SWAPS:
        for kind in VARIANTS if l in CHECKS and r in CHECKS else ('',):
            x,y=l+kind,r+kind
            paired=check(outcomes[PRIMARY+'_'+x],outcomes[PRIMARY+'_'+y],info[x],info[y])
            details.append(dict(task=t,left=x,right=y,**paired))
    f=FOLDER/s/(t+'.json');dest=f.with_suffix('.npz')
    if dest.exists():
        with np.load(dest,allow_pickle=False)as a:
            assert set(tracking)==set(a.files)
            for k,v in tracking.items():np.testing.assert_array_equal(v,a[k])
    else:save_npz(dest,**tracking)
    d=dict(archive=sha(dest),reports=reports,details=details)
    if f.exists():assert read(f)==d
    else:publish(f,d)
    return outcomes


def config(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),orders=sha(note(s)),training=sha(LOCK),
           inputs=[current(s,v)for v in DELAYS],source=sha(Path(__file__)),treatment=REFERENCE,
           comparisons=effects(),components=[sha(Path(m.__file__))for m in
             (value_issuecredit,value_issueorders,value_trials,value_pressreader)])


def run(s):
    tic=monotonic();freeze(TRIAL,s,config(s),forecast,False)
    f=FOLDER/s/'complete.json';sig=sha(mark(TRIAL,s))
    if not f.exists():
        rows=[];proof=[];files={}
        for t in TASKS:
            p=f.parent/(t+'.json');d=read(p)
            assert d['archive']==sha(p.with_suffix('.npz'))
            files[t]=sha(p);rows+=d['reports'];proof+=d['details']
        publish(f,dict(source=sig,files=files,table=table(f.with_suffix('.csv'),rows),
            detail=table(f.parent/'swaps.csv',proof),seconds=monotonic()-tic,utc=utc()))
    rec=read(f)
    assert rec['source']==sig and rec['table']==sha(f.with_suffix('.csv'))
    assert rec['detail']==sha(f.parent/'swaps.csv')
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES);run(p.parse_args().phase)

"""Is a long-lead practice day a useful teacher for a short-lead query? Evidence stays identical."""
from value_revisionclock import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,
     table,utc,monotonic,lru_cache,Counter,defaultdict,EARLY,TRAIN,CLOSE,FITSTAGES,informative,state,
     DAY,HOME,NOW,CANDIDATES,READERS,library,stamp,sealed,returns,balanced,TOL,lag,LOCATION)
from value_pairpulse import ledger,save_npz,CLOCK,FRESH,EDIT,UNION,STALE,PHASES,UNIT
from value_pairindex import (context,order,EPSILON,passage,correct,ASK,NEWEST,query,signature,bank,examples,
        initial_queries,FACT,query_results,vectors,LIST,VECTOR,receipt)
from value_check import metrics,vote
from unittest.mock import patch
import value_pairpulse,value_revisionclock,value_pairindex

MODEL=LOCATION/'matched'
DIAGNOSIS=LOCATION/'history.json'
REFERENCE='pooled'
TREAT='same_lead'
STRICT=(REFERENCE,TREAT)
PREDICT=(FRESH,EDIT,UNION,STALE,CLOCK)
PHASES_=(TRAIN,*PHASES)


def dated(t,s,design):
    a=library(t,s,design);seconds=lag(state(t,s),a)
    labels=[digest([str(g),int(seconds[j])])for g,j in zip(a['group'],a['pos'])]
    return a|dict(group=np.array(labels,str))


def sensitive(t,phase=TRAIN):
    groups=defaultdict(set)
    for s in dict.fromkeys((*FITSTAGES,phase)):
        a=library(t,s,NOW)
        diff=lag(state(t,s),a)
        for name,i in zip(a['group'],a['pos']):groups[name].add(int(diff[i]))
    return any(len(k)>1 for k in groups.values())


def compute(t,s):
    before=sealed(t,s)
    # Avoid an unnecessary repeated fit for a series with a single lead time.
    if t not in informative()or not sensitive(t,s):return {}
    with patch.object(value_pairpulse,'library',dated):after=ledger(t,s,NOW)
    for name in set(before)-set(READERS)-{'group'}:np.testing.assert_array_equal(before[name],after[name])
    return {k:after[k]for k in READERS}


def mark(s):return MODEL/s/'complete.json'


def spec(s):
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),scope=s,batch=UNIT,
        reference=[sha(stamp(k,NOW))for k in dict.fromkeys((*FITSTAGES,s))],
        code=[sha(Path(m.__file__))for m in (value_pairpulse,value_revisionclock,value_pairindex)])


def run(s):
    tic=monotonic();cfg=spec(s);f=mark(s)
    if f.exists():assert read(f)['spec']==cfg;return
    files={}
    for t in TASKS:
        p=f.parent/(t+'.json');dest=p.with_suffix('.npz')
        if not p.exists():
            x=compute(t,s)
            if x:
                if not dest.exists():save_npz(dest,**x)
                else:
                    with np.load(dest,allow_pickle=False)as a:
                        assert set(a)==set(x)
                        for k,v in x.items():np.testing.assert_array_equal(v,a[k])
            publish(p,dict(spec=cfg,values=sha(dest)if x else None))
        rec=read(p)
        assert rec['spec']==cfg and (rec['values']is None or rec['values']==sha(dest))
        files[t]=sha(p)
    publish(f,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,len(files))


@lru_cache(21)
def packet(t,s):
    f=mark(s);m=read(f);p=f.parent/(t+'.json');a=read(p);dest=p.with_suffix('.npz')
    assert m['spec']==a['spec']==spec(s)and sha(p)==m['files'][t]
    if a['values']is None:return sealed(t,s)
    assert sha(dest)==a['values']
    with np.load(dest,allow_pickle=False)as v:return sealed(t,s)|dict(v)


def summaries(t):
    if t not in informative():return []
    b=context(t,TRAIN);v=packet(t,TRAIN);a=b['d'];ix=b['ix'];z=b['z']
    np.testing.assert_array_equal(a['slots'],v['slots'])
    if not a['pos'].size:return []
    literal=bank()[signature(query(SPEC[t]['question']))]
    requests={ASK:order(b,b['v']@literal),NEWEST:order(b,np.zeros(len(b['pos'])))}
    rows=[];k=z['p'].shape[-1]
    for view in PREDICT:
        plans=dict(requests)
        for group,r in examples()[t].items():
            if r['view']==view:plans[group]=query_results(b,initial_queries()[t][group][FACT],vectors())
        for name,q in plans.items():
            n=len(q);a0=passage(a[view],q);a1=passage(v[view],q)
            for label,x in zip(STRICT,(a0,a1)):
                p=correct(z['p'][:,ix],x,np.ones(n))
                pred=(z['off'][:,ix]+z['slope'][:,ix]*p).argmax(-1)
                for part,sub in zip(('whole','first','last'),(np.arange(n),*np.array_split(np.arange(n),2))):
                    y=b['y'][sub]
                    truth=np.eye(k)[y]
                    h=p[:,sub];j=pred[:,sub];current=z['p'][:,ix[sub]];earlier=z['pred'][:,ix[sub]]
                    g=.5*(((current-truth)**2-(h-truth)**2).sum(-1)).mean(0)
                    m=metrics(z,y,j,h)
                    old=metrics(z,y,earlier,current)
                    f=vote(earlier,k)==y;c=vote(j,k)==y
                    rows.append(dict(task=t,lead=label,reader=view,question=name,part=part,n=len(sub),
                      served=int((q[sub]>=0).sum()),moves=int(np.any(j!=earlier,0).sum()),
                      improved=int((c&~f).sum()),harmed=int((f&~c).sum()),brier=float(g.sum()),
                      f1=m['macro_f1'],kappa=m['kappa'],ba=m['ba'],auroc=m['auroc'],
                      delta_f1=m['macro_f1']-old['macro_f1'],delta_auc=m['auroc']-old['auroc']))
    return rows


def diagnose():
    tic=monotonic();cfg=spec(TRAIN)|dict(lookup=sha(mark(TRAIN)),earliest=sha(LIST),bank=sha(receipt(VECTOR)))
    f=DIAGNOSIS
    if f.exists():
        x=read(f);assert x['spec']==cfg and x['rows']==sha(f.with_suffix('.csv'));return
    rows=[]
    for t in TASKS:
        rows.extend(summaries(t));print(utc(),t,len(rows),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,rows=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=(*PHASES_,'diagnose'))
    a=p.parse_args()
    if a.phase=='diagnose':diagnose()
    else:run(a.phase)

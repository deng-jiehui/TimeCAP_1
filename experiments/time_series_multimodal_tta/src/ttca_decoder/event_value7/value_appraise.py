"""Price a query by checking proxy prediction skill on a later, already settled interval."""
from value_bottleneck import (AREA,STUDY,SEED,SEEDS,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,
    ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,FIELDS,ACTUAL,
    menu,settle,limit,SIGN,SURFACE,TAPE,WEEKLY,SPEC,history,request,write,REVISION,verify,clean,w,SYSTEM,LIMIT,
    labels,fixed,relation,MARK,reports,evaluate,decode,normal,center,STYLES,INTENT,MIN,inventory,title,
    full_cfg,PREFIX,SCHEMAS,ground,MATCH,reply,assay,measurements,controls,state,save_npz,slope,adjust,
    posterior,training,stats,moved,summary,previous,current,role,brier,vote,load,mark as prior,params,basis,
    REPRESENT,METHODS)
from value_skills import logits,softmax
from value_issueplan import orders,AUTO
import value_bottleneck,value_issueplan
from itertools import product

SCHEDULE=STUDY/'credit'
STAGES=('cal','review')
PROPOSALS=('settled','plain','shuffle','open','factual','semantic','statistical')
AGENTS=(*PROPOSALS,*AUTO)
LEAD='settled'
DEFAULT='reported'
MODEL='via'
EPS=1.e-9


def periods(s):return [a for a in previous(s)if a!='early']


def subject(path):return path if path in STYLES else LEAD


@lru_cache(512)
def paths(t,path):
    # A plan is fixed before seeing a current bulletin. Query results may still be entirely absent.
    key=subject(path)
    out=[]
    for item in inventory()[t]['rows']:
        if item['mode']!=key or item['status']!='ok':continue
        topic=item['focus'];evidence=ground()[t][topic]
        if path in ('semantic','statistical'):j=evidence[LEAD][path]
        elif path in AUTO:j=-1
        else:j=evidence[path]['index']
        out.append((key+'/'+topic,j,item['index']))
    return tuple(out)


def ordered(t,s,path,j,n):
    if path in AUTO:return orders(t,s)[path][0]
    return np.full(n,j,int)


def effect(z,d,index,statement,which,method):
    nd=len(z['ix']);i=np.arange(nd)
    view=REPRESENT.index(which)
    pos=d['lookup'][statement]
    hits=(index>=0)&(d['receipt'][index,i]>0)
    ready=hits&d['ready'][view,index,i]
    if method=='direct':diff=d['direct'][view,index,i]
    else:diff=d['effects'][METHODS.index(method),pos,view,index,i]
    w=d['values'][pos,view,index,i]
    if method=='linear':
        p=z['p'].mean(0)
        q=np.maximum(1.e-5,p+diff)
        diff=adjust(logits(q)-logits(p))
    return hits,ready,np.where(ready[:,None],diff,0.),np.where(ready,w,0.)


def verified(t,s,q,z,ok):
    # Transform the late training observation using the reference of precisely the earlier training prefix.
    cut=limit(t,s);h,_=history(t,q)
    visible=np.r_[h['ix'],z['ix'][ok]]
    x=list(settle(t,visible,cut))
    assert max(z['end'][ok])<cut
    n=len(h['ix']);out={}
    for r in inventory()[t]['rows']:
        if r['status']!='ok':continue
        name=r['mode']+'/'+r['focus']
        status,j,expr,v=assay(x,reply(t,r['focus'],r['mode']))
        if v is None:continue
        a,valid=basis(h['context'],controls(z)[ok],v[:n,None],v[n:,None])
        out[name]=(a[n:,0],valid[n:])
    return out


def gain(estimate,fact,available):
    keep=available&np.isfinite(estimate)
    a=estimate[keep];y=fact[keep]
    return dict(n=int(len(a)),g=float(a@(2*y-a)),den=float(y@y),norm=float(a@a),cross=float(a@y))


def changed(y,p,q,a,r,k):
    was=vote(a,k)==y;now=vote(r,k)==y
    y1=np.eye(k)[y]
    diff=q-p
    profit=(brier(p,y)-brier(q,y)).mean(0)
    vals=stats(y,r,q)-stats(y,a,p)
    return dict(n=len(y),g=float(profit.sum()),f=float(vals[:,0].mean()),
        auc=float(vals[:,4].mean())if np.isfinite(vals[:,4]).all()else None,
        linear=float(((y1-p)*diff).sum()/len(p)),quadratic=float((diff*diff).sum()/len(p)),
        fixes=int((~was&now).sum()),harms=int((was&~now).sum()),by_seed=vals[:,0].tolist())


def compare(z,ok,y,delta,ready):
    p=z['p'][:,ok];a=z['pred'][:,ok];k=p.shape[-1]
    q=moved(p,delta[ok])
    pred=(z['off'][:,ok]+z['slope'][:,ok]*q).argmax(-1)
    main=changed(y,p,q,a,pred,k)
    main['hits']=int(ready[ok].sum())
    sign=role(z,delta)[ok]
    active=ready[ok]&np.any(p!=q,axis=(0,2))
    main['bands']={}
    for v in (-1,1):
        use=active&(sign==v)
        gain_=np.mean((brier(p,y)-brier(q,y))[:,use],axis=0)
        main['bands'][str(v)]=dict(n=int(use.sum()),g=float(gain_.sum()))
    return main


def unique(t):
    # Estimate each distinct intervention exactly once even if several proposals have the same landing page.
    seen=set()
    for path in AGENTS:
        for st,j,b in paths(t,path):
            action=(st,path if path in AUTO else j)
            if action in seen:continue
            seen.add(action)
            yield action,path,j


def pos(name,key,view,method):return ':'.join(map(str,(name,key,view,method)))


def assess(t,s,q):
    z,d=load(t,q);at=limit(t,s)
    ok=z['end']<at;y=training(t)[z['ix'][ok]]
    assert int(max(z['end'][ok]))<at
    targets=verified(t,s,q,z,ok)
    metrics={}
    valid=len(np.unique(y))==z['p'].shape[-1]
    base=dict(eligible=valid,n=int(ok.sum()),ids=digest(z['ids'][ok].tolist()),at=at,
              ended=int(max(z['end'][ok])),period=q)
    if not valid:return dict(**base,metrics=metrics)
    reuse={}
    for (name,key),path,j in unique(t):
        orders_=ordered(t,q,path,j,len(z['ix']))
        if name not in targets:continue
        obs,good=targets[name]
        for view,method in product(REPRESENT,METHODS):
            hits,ready,delta,expected=effect(z,d,orders_,name,view,method)
            probe=gain(expected[ok],obs,good&ready[ok])
            alias=delta[ok].tobytes(),ready[ok].tobytes()
            if alias not in reuse:reuse[alias]=compare(z,ok,y,delta,ready)
            ident=pos(name,key,view,method)
            metrics[ident]=dict(proxy=probe,forecast=reuse[alias],issued=int((orders_[ok]>=0).sum()))
    return dict(**base,metrics=metrics,distinct=len(reuse))


def file(s):return SCHEDULE/(s+'.json')


def settings(s):
    return dict(code=sha(Path(__file__)),helpers=[sha(Path(m.__file__))for m in
             (value_bottleneck,value_issueplan)],prefix=[sha(prior(q))for q in periods(s)],role=s,
             probes=sha(MATCH),seed=SEED,seeds=list(SEEDS))


def build(s):
    dest=file(s);cfg=settings(s)
    if dest.exists():
        credit(s);return
    assert not (OUT/'frozen.json').exists()
    start=monotonic();logs={}
    for t in TASKS:
        logs[t]=[assess(t,s,q)for q in periods(s)]
        print(utc(),s,t,[(r.get('distinct',0),len(r['metrics']))for r in logs[t]],round(monotonic()-start,2))
    publish(dest,dict(cfg=cfg,trace=logs,hash=digest(logs),seconds=monotonic()-start,utc=utc()))


@lru_cache(2)
def credit(s):
    d=read(file(s))
    assert d['cfg']==settings(s) and d['hash']==digest(d['trace'])
    return d['trace']


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=STAGES)
    build(cli.parse_args().stage)

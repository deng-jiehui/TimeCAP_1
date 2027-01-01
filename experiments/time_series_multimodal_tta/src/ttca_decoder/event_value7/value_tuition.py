"""Audit incremental effects against a time-shifted search and keeping the already issued forecast."""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap

STYLES=('aligned','signed')
SCENE=ROOT/'costs'
LABELS=('size','offered','read','g','v','old','pair','risk','f','fix','harm',
        'agree','disagree','yes','no','first','last','cost','power')
METHOD='trigger'
STYLE='aligned'
MAIN='skill'
AUTO='global'
BASIS='calendar'


def merit_data(t,s,q,v,mode,style):
    z=base(t,q);d=load(t,q);c=d['focus']
    n=len(c);k=z['p'].shape[-1]
    rows=np.zeros((n,len(LABELS)))
    if n==0 or t not in informative():return rows
    _,mu,theta,a,b=pre(z,d,v,mode,style)
    used=np.flatnonzero(abs(theta)>EPS)
    if len(used)==0:return rows
    subset=z['end']<limit(t,s)
    assert max(z['end'][subset])<limit(t,s)
    y=training(t)[z['ix'][subset]]
    val=prior_value(z,c[used],mu[:,used],a[:,:,used],b[:,:,used])
    read_=val>EPS
    shift,seen,x=response_(t,q,v,mode,style,BASIS)
    lag,was,_=response_(t,q,v,mode,style,BASIS,'previous')
    g,expense,now=quality(z,c[used],y,subset,shift[:,:,used],read_)
    old,_,_=quality(z,c[used],y,subset,lag[:,:,used],read_)
    valid=seen[subset][:,used];past=was[subset][:,used]
    gap=(g-old)*valid*past
    given=z['pred'][:,subset]
    f=fast(now,y,k)-fast(given[:,:,None],y,k)
    old_win=vote(given,k)==y;win=vote(now,k)==y[:,None]
    yes=x[subset][:,used]>0.
    leader=current(z)[0][subset]
    agrees=(shift.mean(0)[subset][:,used]>0.)==(leader[:,None]==c[used])
    first,last=np.array_split(g,2)
    rows[used]=np.column_stack([np.full(len(used),len(y)),read_[subset].sum(0),(valid&read_[subset]).sum(0),
          g.sum(0),np.square(g).sum(0),old.sum(0),gap.sum(0),np.square(gap).sum(0),f.mean(0),
          (win&~old_win[:,None]).sum(0),(~win&old_win[:,None]).sum(0),(g*agrees).sum(0),
          (g*~agrees).sum(0),(g*yes).sum(0),(g*~yes).sum(0),first.sum(0),last.sum(0),
          expense.sum(0),val[subset].sum(0)])
    return rows


def ledger(s):return SCENE/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),base=sha(Path(value_swap.__file__)),stage=s,columns=list(LABELS),
         earlier=[sha(costed(q))for q in periods(s)],styles=list(STYLES),seed=SEED,seeds=list(SEEDS),
         candidate=METHOD,primary=MAIN,incumbent=BASIS,scope=sorted(informative()))


def run(s):
    tic=monotonic();f=ledger(s);params=cfg(s)
    if f.exists():
        for t in TASKS:load_(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={};records=[]
    for t in TASKS:
        meta=tickets(t)[0]
        n=f.parent/(t+'.json');p=n.with_suffix('.npz')
        if not n.exists():
            dt=monotonic()
            x=np.stack([np.stack([np.stack([np.stack([merit_data(t,s,q,v,m,r)
                     for v in ALL])for m in TYPES])for r in STYLES])for q in periods(s)])
            assert np.isfinite(x).all()
            if not p.exists():save_npz(p,x=x)
            else:
                with np.load(p,allow_pickle=False)as saved:np.testing.assert_array_equal(x,saved['x'])
            publish(n,dict(cfg=params,hash=sha(p),seconds=monotonic()-dt,utc=utc()))
        r=read(n);assert r['cfg']==params and r['hash']==sha(p)
        files[t]=sha(n)
        with np.load(p,allow_pickle=False)as src:x=src['x']
        for i,j,h,w,a in np.argwhere(x[...,1]>0):
            row=meta[a];v=ALL[w]
            records.append(dict(task=t,when=periods(s)[i],model=STYLES[j],input=TYPES[h],proposer=v,
                 j=a,topic=row['topic'],focus=row['focus'],words=' '.join(row['tags'][k]for k in row['choices'][v]),
                 **dict(zip(LABELS,x[i,j,h,w,a],strict=True))))
        print(utc(),t,len(records),round(monotonic()-tic,1))
    publish(f,dict(cfg=params,files=files,summary=table(f.with_suffix('.csv'),records),seconds=monotonic()-tic,utc=utc()))


@lru_cache(14)
def load_(t,s):
    f=ledger(s);n=f.parent/(t+'.json');p=n.with_suffix('.npz');m=read(f);info=read(n)
    assert m['cfg']==info['cfg']==cfg(s)and sha(n)==m['files'][t]and sha(p)==info['hash']
    with np.load(p,allow_pickle=False)as src:return src['x']


@lru_cache(512)
def history_(t,s,v,mode,rule):
    a=load_(t,s)[:,STYLES.index(rule),TYPES.index(mode),ALL.index(v)]
    scores={k:a[:,:,j].sum(0)for j,k in enumerate(LABELS)}
    scores['f']=(a[:,:,LABELS.index('f')]*a[:,:,0]).sum(0)/scores['size'].clip(min=1)
    return scores


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('s',choices=DEPLOY);run(p.parse_args().s)

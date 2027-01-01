"""Quote the value of a query and retain distinct credits for refusing to search and refusing to act."""
from value_hearing import (SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,publish,save_npz,table,
      sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,state,training,posterior,
      sheets,data,WORDS,frequency,CONTRACT,defaultdict,Counter,SPEC,vote,stats,MOMENTS,shape,EPS,eligible,
      current,reach,previous,role,moved,brier,GUIDANCE,SPC,VX,PUBLIC,QUOTE,WEATHER,ROOT,BOOK,ASK,MEASURE,
      VARIANTS,TYPES,cases,token,cfg,decode,evaluate,lessons_,syntax,heading,responses,aliases,similarity,
      DEST,ROUTES,AUTO,manual,labels,mark as parent,load,MODES,SUBSETS,delivery,strict,absent,freeze,
      review_calibration,pick,result,snapshot,BOUND)
from value_foilworth import fast
import value_hearing,value_foilworth,value_revelation

DIR=ROOT/'proceeds'
FRACTION=1.
KEYS=('n','responses','alter','g','v','f','defend_n','defend_g','contest_n','contest_g','fix','harm')
EPSILON=1.e-10


def periods(s):return tuple(q for q in previous(s)if q!='early')


def outcomes(z,y,delta,seen,ok):
    # Each column is a possible one-report decision. The same hold positions are charged to each route.
    p=z['p'][:,ok];k=p.shape[-1]
    dy=delta[ok];visible=seen[ok];use=reach(z)[ok]
    dy=np.where(use[:,None,None],dy*FRACTION,0.)
    q=moved(p[:,:,None,:],dy)
    pred=(z['off'][:,ok,None,:]+z['slope'][:,ok,None,:]*q).argmax(-1)
    a=z['pred'][:,ok]
    f=fast(pred,y,k)-fast(a[:,:,None],y,k)
    before=vote(a,k)==y
    actual=vote(pred,k)==y[:,None]
    gap=q-p[:,:,None,:]
    gain=np.mean(np.sum(gap*(np.eye(k)[y][None,:,None,:]-p[:,:,None,:]-.5*gap),axis=-1),axis=0)
    side=role(z,delta.transpose(1,0,2))[:,ok].T
    active=np.ptp(dy,axis=-1)>EPS
    assert not np.any(active&~visible)
    defense=active&(side>0);challenge=active&(side<0)
    wrong=~before
    scores=np.stack([np.broadcast_to(use.sum(),(len(dy[0]),)),(visible&use[:,None]).sum(0),active.sum(0),
          gain.sum(0),(gain**2).sum(0),f.mean(0),(defense).sum(0),(gain*defense).sum(0),
          challenge.sum(0),(gain*challenge).sum(0),(wrong[:,None]&actual).sum(0),
          (before[:,None]&~actual).sum(0)],axis=-1)
    assert np.isfinite(scores).all()
    return scores


def offer(z,t,route,f='title'):
    sims=similarity(t,z,route,f)
    return np.where(np.isfinite(sims).any(1),sims.argmax(1),-1)


def mapping(t,z,routes=ROUTES,f='title'):
    # A route can always be declined. Never replace a failed or missing request by the next document.
    return np.stack([offer(z,t,key,f)for key in routes],axis=-1)


def read_at(x,j):
    idx=np.arange(len(j)).reshape(len(j),*([1]*(j.ndim-1)))
    v=x[idx,np.maximum(j,0)]
    return np.where((j>=0).reshape(j.shape+(1,)*(v.ndim-j.ndim)),v,0)


def summarize(t,q,s):
    z,d=load(t,q)
    cut=limit(t,s)
    ok=z['end']<cut
    assert max(z['end'][ok])<cut
    y=training(t)[z['ix'][ok]]
    n,m=d['observed'].shape
    options=['issue'+str(j)for j in range(m)]+list(ROUTES)
    idx=np.column_stack([np.broadcast_to(np.arange(m),(n,m)),mapping(t,z)])
    mask=read_at(d['observed'],idx).astype(bool)
    pack=[]
    for j,style in enumerate(MODES):
        delta=read_at(d['score'][j],idx)
        line=outcomes(z,y,delta,mask,ok)
        for r,values in zip(options,line,strict=True):
            pack.append(dict(task=t,stage=q,eligible=t in eligible(),size=int(ok.sum()),route=r,
                 style=style,**dict(zip(KEYS,map(float,values),strict=True))))
    return pack


def file(s):return DIR/(s+'.json')


def config(s):
    return dict(program=sha(Path(__file__)),past=[sha(parent(q))for q in periods(s)],stage=s,
      seed=SEED,seeds=list(SEEDS),levels=list(MODES),ranking=list(ROUTES),degree=FRACTION,cap=BOUND,
      support=sorted(eligible()),parents=[sha(Path(m.__file__))for m in
                 (value_hearing,value_foilworth,value_revelation)])


def run(s):
    f=file(s);spec=config(s);tic=monotonic()
    if f.exists():
        credit(s)
        return
    assert not (OUT/'frozen.json').is_file()
    full={};rows=[]
    for t in TASKS:
        data_=[]
        if t in eligible():
            for q in periods(s):data_.extend(summarize(t,q,s))
        full[t]=data_;rows+=data_
        print(utc(),s,t,len(data_),round(monotonic()-tic,1))
    publish(f,dict(cfg=spec,tasks=full,hash=digest(full),table=table(f.with_suffix('.csv'),rows),
         seconds=monotonic()-tic,utc=utc()))


@lru_cache(2)
def credit(s):
    f=file(s);meta=read(f);d=meta['tasks']
    assert meta['cfg']==config(s)and meta['hash']==digest(d)and meta['table']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(32)
def matrix(t,s):
    rows=defaultdict(list)
    for r in credit(s)[t]:rows[r['route'],r['style']].append(r)
    results={}
    for pair,group in rows.items():
        total={k:sum(r[k]for r in group)for k in KEYS}
        total['f']=sum(r['size']*r['f']for r in group)/max(1,sum(r['size']for r in group))
        total['repeat']=sum(r['g']>0. for r in group)
        total['profitable']=all(r['g']>0. for r in group)
        results[pair]=total
    return results


def price(v,rule='proper'):
    if v['alter']<=0 or v['g']<=EPSILON:return 0.
    if rule=='paired'and v['f']<=EPSILON:return 0.
    if rule=='repeat'and not v['profitable']:return 0.
    if rule=='win'and v['fix']<=v['harm']:return 0.
    if rule=='evidence':return v['g']/(v['v']+1.)**.5
    return v['g']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=SUBSETS)
    run(p.parse_args().stage)

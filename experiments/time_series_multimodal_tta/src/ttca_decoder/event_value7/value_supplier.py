"""Resolve agent requests to a dated public data service, with no operator-provided symbol list.

The available public connector is an allow-list, not an arbitrary model-supplied URL. The union of
all proposed instruments goes to every policy. Quotes are not official settlement prices.
"""
from value_expansion import (IDEAS,ROOT,STAMP,informative,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,
       ArgumentParser,monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,
       save_npz,fixed,SPEC,training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,
       moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,
       STATION,ARTICLE,VIEW,MIN,periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,
       re,legacy,write,request,REVISION,SYSTEM,LIMIT,verify,CONNECTIONS,SERVICE,ALMANAC,shelf,response,schedule,
       MARKET,REGULAR,aligned,NAMES,VERSIONS,proposals,symbols,reports)
from value_tickbook import (YEARS,fetch_price,patch,panel,timeline,pd,file as original,OFFSET,LAG)
from value_wire import download,check,target,flock,LOCK_EX,LOCK_NB
import value_expansion,value_tickbook,value_marketwire,value_wire,os

from value_laboratory import entries,DEST
import value_laboratory

STORE=ROOT/'quotes'
NOTE=STORE/'complete.json'
PENDING=STORE/'unavailable'


@lru_cache(1)
def requests_():
    out=defaultdict(list)
    for row in [*reports(),*entries()]:
        if not row['eligible']:continue
        for s in row['symbols'].split():
            if s not in CONNECTIONS:continue
            out[s].append([row[k]for k in ('task','lane','version')])
    return dict(sorted(out.items()))


def acquire(s,y,offline):
    assert s in requests_()and y in YEARS
    q=PENDING/(s+'_'+str(y)+'.json')
    if q.exists():return read(q)
    with patch.object(value_wire,'MARKETS',value_wire.MARKETS|CONNECTIONS):
        r,reason=download(s,y,offline)
    if r['status']!='ok':publish(q,r)
    print(utc(),s,y,reason,r['status'],r.get('n',0),flush=True)
    return r


def publish_panel(s,annual):
    f=STORE/(s+'.json');p=f.with_suffix('.npz')
    keys=[v.get('sha256',v['status'])for v in annual]
    if f.is_file():
        info=read(f)
        assert keys==info['raw']and p.exists()and info['file']==sha(p)
        return info
    tic=monotonic()
    with patch.object(value_wire,'MARKETS',value_wire.MARKETS|CONNECTIONS):
        seq=[fetch_price(s,y)for y,rec in zip(YEARS,annual,strict=True)if rec['status']=='ok']
    if not seq:return None
    clock=timeline()
    a=pd.concat(seq)
    a=a.loc[(a.index<int(clock.max()))&~a.index.duplicated(keep=False)].sort_index()
    assert a.index.is_unique and a.index.max()<clock.max() and np.all(a.values>0.)
    price,known=panel(a.index.to_numpy(),a.values,clock)
    keep=(known>0).any(1)
    if not np.any(keep):return None
    pack=dict(clock=clock[keep],bid=price[keep],when=known[keep])
    if not p.exists():save_npz(p,**pack)
    else:
        with np.load(p,allow_pickle=False)as src:
            for k,v in pack.items():np.testing.assert_array_equal(src[k],v)
    counts=dict(stored=int(keep.sum()),endpoint=int((known[:,-1]>0).sum()))
    info=dict(raw=keys,from_=requests_()[s],file=sha(p),counts=counts,utc=utc(),seconds=monotonic()-tic)
    publish(f,info)
    return info


def cfg():
    return dict(code=sha(Path(__file__)),source=sha(IDEAS),additional=sha(DEST),clock=sha(SETUP),preflight=sha(STAMP),
      policy='union of supported proposals, every comparator shares all releases',
      seed=SEED,years=list(YEARS),references=[sha(Path(v.__file__))for v in
           (value_expansion,value_tickbook,value_wire,value_marketwire,value_laboratory)])


def build(offline):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    tic=monotonic();params=cfg()
    if NOTE.exists():
        assert params==read(NOTE)['params']
        for code in additional():load(code)
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];files={}
    print(utc(),'requested',requests_())
    with (value_wire.ROOT/'reception.lock').open('a+')as guard:
        flock(guard,LOCK_EX|LOCK_NB)
        for s in requests_():
            annual=[]
            for y in YEARS:
                info=acquire(s,y,offline)
                rows.append(dict(code=s,year=y,status=info['status'],count=info.get('n',0),url=info['url'],
                                 sha=info.get('sha256','')))
                annual.append(info)
            q=publish_panel(s,annual)
            if q:
                print(utc(),s,q['counts'])
                files[s]=sha(STORE/(s+'.json'))
    publish(NOTE,dict(params=params,annual=rows,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def additional():
    q=read(NOTE);assert q['params']==cfg()
    return list(sorted(q['files']))


@lru_cache(24)
def load(s):
    q=read(NOTE);f=STORE/(s+'.json');p=f.with_suffix('.npz')
    assert q['params']==cfg()and sha(f)==q['files'][s]and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    assert np.all(d['when']<=d['clock'][:,None]+OFFSET[None,:]-LAG)
    return d


def path(s,clock):
    if s in MARKET:return aligned(s,clock)
    d=load(s)
    ids=d['clock'].searchsorted(clock).clip(max=len(d['clock'])-1)
    ok=d['clock'][ids]==clock
    return np.where(ok[:,None],d['bid'][ids],np.nan),np.where(ok[:,None],d['when'][ids],0)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true');build(p.parse_args().offline)

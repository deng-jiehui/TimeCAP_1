"""Select dated editions for the exact target interval. Audit only against archived forecast maps."""
from value_isohyets import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,records,
    GROUPS,SIGNED,LEVELS,geography,matrix,save_npz)
from value_footprint import observed,names as scanfile,WORDING,SITES as ORDER
import value_isohyets,value_footprint

LOCATION=OUTPUT/'locations'
CHECK=LOCATION/'audit.json'
UNITS=('listed','km','signed_log_km')
EXTRA=H
DAILY='daily'


def district(t):
    a=set(locations(t))&set(REGIONS)
    assert len(a)<=1
    if a:return REGIONS[next(iter(a))]


def covers(row,cut,start,end,delay=0):
    return row['start']==start and row['end']==end and row['available']+delay<cut


def select(rows,indices,cut,start,end,delay=0):
    # More than one packet at the same clock is ambiguous if the quoted contours differ.
    if end-start!=DAY or cut>start:return [-1,-1,-1]
    versions=defaultdict(list)
    for i in indices:
        r=rows[i]
        if covers(r,cut,start,end,delay):versions[r['available']].append(i)
    if not versions:return [-1,-1,-1]
    def unique(js):
        if len({rows[j]['page']for j in js})!=1:return -1
        return min(js)
    keys=sorted(versions)
    best=unique(versions[keys[-1]])
    early=[k for k in keys if k<keys[-1]and start-k<DAY]
    previous=[k for k in keys if k<keys[-1]and start-k>=DAY]
    return [best,unique(versions[early[0]])if early else -1,
            unique(versions[previous[-1]])if previous else -1]


@lru_cache(1)
def groups():
    rows,_=matrix()
    index=defaultdict(list)
    for i,r in enumerate(rows):
        assert r['end']==r['start']+DAY and r['available']<r['start']
        index[r['start']].append(i)
    return dict(index)


def assign(cuts,starts,ends,delay):
    assert delay>=0
    rows,_=matrix()
    return np.array([select(rows,groups().get(a,[]),c,a,b,delay)
            for c,a,b in zip(cuts,starts,ends,strict=True)],int).reshape(-1,3)


def metrics(d):
    wet=d[...,0];distance=d[...,1]
    signed=(2*wet-1.)*np.log1p(distance)
    return np.stack((wet,distance,signed),axis=-1)


def stations(city):
    names,cities,_=geography()
    return [i for i,c in enumerate(cities)if c==city]


def signals(city,refs):
    # One packet is one retrievable measurement set. Additional vintage columns require additional packets.
    places=stations(city)
    d=matrix()[1][:,places]
    hit=refs>=0
    result=np.full((*refs.shape,*d.shape[1:]),np.nan)
    result[hit]=d[refs[hit]]
    return metrics(result)


def inspect(t,delay):
    z=data(t);city=district(t)
    visible=assign(z['times'],z['start'],z['end'],delay)
    x=signals(city,visible)
    rows,_=matrix()
    for i,group in enumerate(visible):
        for j in group:
            assert j<0 or covers(rows[j],z['times'][i],z['start'][i],z['end'][i],delay)
    count=[]
    for stage in ('support','fit','cal','review'):
        k=z['source']=='support'
        if stage!='support':k=(~k)&(z['stage']==stage)
        a,b,c=visible[k].T;wet=x[k,0,0,0,0]
        v=wet[np.isfinite(wet)]
        count.append(dict(task=t,stage=stage,delay=delay,n=int(k.sum()),active=int((a>=0).sum()),
         preliminary=int((b>=0).sum()),yesterday=int((c>=0).sum()),onsite=len(v),wet=int(v.sum()),
         final=sum(rows[i]['final']for i in a[a>=0])))
    return visible,count


def compare(items,field,threshold):
    # Verification of the encoding only, using the same publisher's maps. No target labels.
    x=items[:,:,field];y=items[:,:,threshold]
    exists=np.isfinite(x)&np.isfinite(y)
    strong=exists&((y==0.)|(y==1.))
    return dict(n=int(exists.sum()),unanimous=int(strong.sum()),agree=int(((x==y)&strong).sum()),
         majority=int(((x==(y>.5))&exists).sum()))


def check_maps():
    scans=observed(DAILY);cities=list(ORDER)
    names=geography()[0];centers=[names.index(c)for c in cities]
    rows,values=matrix();out=[]
    common=[(k,WORDING.index(next(x for x in WORDING if x.endswith(' '+str(v)+' inch'))))
        for k,v in enumerate(LEVELS)if any(x.endswith(' '+str(v)+' inch')for x in WORDING)]
    assert common==[(0,0),(1,2),(2,3)]
    for f in (True,False):
        matches=[]
        for (lo,day),snapshot in scans.items():
            assert day==1
            ok=[j for j in groups().get(lo,[])if rows[j]['final']==f and lo-rows[j]['available']<DAY]
            if not ok:continue
            j=select(rows,ok,lo,lo,lo+DAY)[0]
            if j<0:continue
            matches.append(np.concatenate([values[j,centers][:,:,0],snapshot['values']],axis=1))
        for k,v in common:
            out.append(dict(final=f,threshold=LEVELS[k],dates=len(matches),
                        **compare(np.asarray(matches),k,len(LEVELS)+v)))
    return out


def config():
    return dict(script=sha(Path(__file__)),input=sha(SETUP),forecasts=sha(SIGNED),images=sha(scanfile(DAILY)),
           region=sha(Path(value_footprint.__file__)),levels=list(LEVELS),seed=SEED,seeds=list(SEEDS),
           delay=EXTRA,features=list(UNITS),signals=sha(Path(value_isohyets.__file__)))


def run():
    tic=monotonic();cfg=config()
    if CHECK.exists():assert validated_()==cfg;return
    records=[];values={}
    for t in TASKS:
        if district(t)is None:continue
        for lag in (0,EXTRA):
            a,b=inspect(t,lag)
            records+=b;values[f'{t}_{lag}']=a
    dest=CHECK.with_suffix('.npz')
    if dest.exists():
        with np.load(dest,allow_pickle=False)as z:
            for k,v in values.items():np.testing.assert_array_equal(z[k],v)
    else:save_npz(dest,**values)
    counts=check_maps()
    publish(CHECK,dict(spec=cfg,summary=table(CHECK.with_suffix('.csv'),records),
           comparison=table(CHECK.parent/'consistency.csv',counts),utc=utc(),ledger=sha(dest),seconds=monotonic()-tic))
    print(utc(),counts,flush=True)


@lru_cache(1)
def validated_():
    m=read(CHECK)
    assert m['spec']==config()and m['ledger']==sha(CHECK.with_suffix('.npz'))
    assert sha(CHECK.with_suffix('.csv'))==m['summary']and m['comparison']==sha(CHECK.parent/'consistency.csv')
    return m['spec']


def ticket(t,index,delay):
    validated_()
    assert delay in (0,EXTRA)
    with np.load(CHECK.with_suffix('.npz'),allow_pickle=False)as z:return z[f'{t}_{delay}'][index]


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()

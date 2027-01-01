"""Join observations for an offline information probe. This union is not a single paid lookup."""
from value_channels import (TASKS,SPEC,OUT,CACHE,Path,SEED,SEEDS,SETUP,data,sha,publish,read,save_npz,
           digest,monotonic,utc,Counter,DAY,defaultdict,np,table,ArgumentParser,lru_cache,shelf,BASE,
           CODES,GUIDANCE,WEATHER,PUBLIC,QUOTE,ALERT,TERM)
from value_updates import note,records,reports,EDITION
from value_last import CONTROL
from value_windowfeed import index,catalog,get,DRIFT,POINT,MAP
from value_register import REGIONS,SITES,WORDING,observed,locations,mapfile
from value_skills import normalize
from value_marketwire import VOLATILITY
import value_channels,value_windowfeed,value_updates,value_footprint,value_skills

AREA=OUT/'discovery/information'
MARK=AREA/'complete.json'
QPF='WPC 24 hour precipitation outlook'
PACKETS=('outlook','surveillance','quotes','notices','volatility','other')
FIXED_EQUIVALENT='additional feeds'
OLD=(CODES[0],CODES[1],CODES[2])
MODULES=(value_channels,value_windowfeed,value_updates,value_footprint,value_skills)


def fields(t):
    for (g,issuer,title),f in shelf(t).items():
        group={GUIDANCE:'outlook',WEATHER:'surveillance',QUOTE:'quotes',PUBLIC:'notices',
               TERM:'volatility'}.get(g,'notices')
        yield group,g,issuer,title,f['time'],f['x'],f['terms']
    z=data(t)
    for label in reports(t):
        if label==CONTROL:continue
        r=records(t,label)
        g='outlook' if label==EDITION else FIXED_EQUIVALENT
        a,b=r['values'].transpose(1,0,2)
        yield g,label,label,label,r['times'][:,1],np.column_stack([b,b-a]),list(r['terms'])+[
              'difference '+k for k in r['terms']]
    names={v+' implied volatility'for v in VOLATILITY.values()}
    for case,label in [('transport',DRIFT),('releases',POINT)]+[('releases',n)for n in sorted(names)]:
        r=get(t,case,label)
        if not r:continue
        g='volatility' if label in names else ('outlook' if label==POINT else 'surveillance')
        yield g,label,label,label,r['times'][:,1],r['values'][:,1],r['terms']
    for area in set(locations(t))&set(REGIONS):
        city=REGIONS[area]
        pos=list(SITES).index(city)
        clock=np.zeros(len(z['times']),int)
        x=np.full((len(clock),len(WORDING)),np.nan)
        for i,a in enumerate(z['times']):
            if z['source'][i]=='support':continue
            target=int(z['start'][i]);h=1+int((target-a)//DAY)
            assert target-a in (0,DAY)
            row=observed('daily'if h==1 else 'deferred').get((target,h))
            if not row:continue
            assert row['validity']==(target,z['end'][i]) and row['ts']<a
            clock[i]=row['ts']
            x[i]=row['values'][pos]
        yield 'outlook',QPF,QPF,city+' '+QPF,clock,x,WORDING


def specification():
    return dict(files=[sha(k)for k in (BASE/'complete.json',note(),index('transport'),index('releases'),
                mapfile('daily'),mapfile('deferred'),SETUP)],
            sources=[sha(Path(m.__file__))for m in MODULES]+[sha(Path(__file__))],seed=SEED)


def build(t):
    z=data(t);cols=[];recs=[];clocks=[];summary=[]
    for typ,g,issuer,title,stamp,x,terms in fields(t):
        x=x.copy()
        assert x.shape==(len(z['ids']),len(terms))
        mature=(stamp>0)&(stamp<=z['times'])&(z['source']!='support')
        assert np.all(stamp<=z['times'])
        assert not np.isinf(x).any()
        x[~mature]=np.nan
        j=len(recs)
        recs.append([typ,g,issuer,title])
        summary.append(dict(task=t,i=j,collection=typ,family=g,issuer=issuer,title=title,
                         columns=len(terms),usable=int(np.isfinite(x).any(1).sum())))
        clocks.append(np.where(mature,stamp,0))
        cols.append((x,list(terms)))
    group=np.concatenate([np.full(len(n),i)for i,(x,n)in enumerate(cols)])
    return dict(ids=z['ids'],time=np.stack(clocks,axis=1),matrix=np.column_stack([x for x,n in cols]),
        group=group,records=recs,names=sum((names for x,names in cols),[])),summary


def make():
    tic=monotonic();cfg=specification()
    if MARK.is_file():
        assert read(MARK)['spec']==cfg
        for t in TASKS:load(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};rows=[]
    for t in TASKS:
        d,report=build(t)
        dest=AREA/(t+'.npz')
        if dest.is_file():
            with np.load(dest,allow_pickle=False)as f:
                for k,v in d.items():np.testing.assert_array_equal(f[k],v)
        else:save_npz(dest,**d)
        files[t]=sha(dest);rows.extend(report)
        print(t,len(report),d['matrix'].shape)
    publish(MARK,dict(spec=cfg,files=files,catalogue=table(AREA/'records.csv',rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def load(t):
    path=AREA/(t+'.npz')
    ledger=read(MARK)
    assert ledger['spec']==specification()and sha(path)==ledger['files'][t]
    with np.load(path,allow_pickle=False)as f:d=dict(f)
    np.testing.assert_array_equal(d['ids'],data(t)['ids'])
    return d


if __name__=='__main__':
    ArgumentParser().parse_args()
    make()

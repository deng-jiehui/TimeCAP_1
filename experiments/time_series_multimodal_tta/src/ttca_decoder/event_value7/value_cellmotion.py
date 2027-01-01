"""Bearing and inward movement of archived echo footprints. No pixels after the cutoff."""
from value_raster import (CLOCKS,REGIONS,SITES,SIZE,WIDTH,BLOCK,mesh,block,report,receipt,
     CACHE as CELLS,np,Path,read,sha,digest,lru_cache,monotonic,publish,utc,ArgumentParser,save_npz,OUT)
from value_mosaic import locations
from value_momentary import (ROOT,SEED,SEEDS,SETUP,TASKS,data,record,brief,SERIES)
import value_raster,value_mosaic,value_momentary

DIR=ROOT/'propagation'
NOTE=DIR/'complete.json'
SCALE=(25,75,150)
BEARINGS=('all','north','northeast','east','southeast','south','southwest','west','northwest')
NAMES=('inner echo','middle echo','outer echo','inner change','middle change','outer change',
       'inward contrast','radial contraction km','growth','peak concentration')
EPS=1.e-8


@lru_cache(4)
def geometry(site):
    _,r,e,s=mesh(site)
    north=-block(np.broadcast_to(s,r.shape))
    east=block(np.broadcast_to(e,r.shape))
    radius=np.hypot(north,east)
    angles=np.arctan2(east,north)
    maps=[]
    for i in range(len(BEARINGS)):
        # Cosine support of +/- 45 degrees with total weight 1 at each bearing.
        if not i:weight=np.ones_like(radius)
        else:
            arc=np.abs(np.angle(np.exp(1j*(angles-(i-1)*np.pi/4))))
            weight=np.where(arc<np.pi/4,.5+.5*np.cos(arc*4.),0.)
        planes=[]
        for start,end in zip((0,)+SCALE[:-1],SCALE,strict=True):
            cells=weight*((start<=radius)&(radius<end))
            assert np.sum(cells)>0
            planes.append(cells/cells.sum())
        maps.append(planes)
    return np.stack(maps).reshape(len(maps)*len(SCALE),-1)


def movement(a,b):
    # These summaries are proxies of radial transfer; local decay and growth can resemble translation.
    coords=np.array([.5*(l+h)for l,h in zip((0,)+SCALE[:-1],SCALE,strict=True)])
    assert a.shape==b.shape and a.shape[-1]==len(coords)
    def centroid(x):return (x@coords)/x.sum(-1).clip(min=EPS)
    supported=(a.sum(-1)>EPS)&(b.sum(-1)>EPS)
    motion=np.where(supported,centroid(a)-centroid(b),np.nan)
    flux=a[...,1:]*b[...,:-1]-b[...,1:]*a[...,:-1]
    diff=(b-a).mean(-1)
    return np.concatenate([b,b-a,flux.sum(-1,keepdims=True),motion[...,None],diff[...,None],
                         b.max(-1,keepdims=True)],axis=-1)


def parent():
    f=receipt(CLOCKS);p=f.with_suffix('.npz')
    meta=read(f)
    assert meta['file']==sha(p)and meta['spec']['program']==sha(Path(value_raster.__file__))
    with np.load(p,allow_pickle=False)as d:
        assert d['sites'].tolist()==list(SITES)
        return d['times']


def cells(ts,record):
    assert record['status']=='ok'and record['modified']<=ts+1200
    f=CELLS/(str(ts)+'.npz')
    with np.load(f,allow_pickle=False)as a:
        assert str(a['source'])==record['sha256']and str(a['code'])==sha(Path(value_raster.__file__))
        x=a['field']
    assert x.shape==(len(SITES),SIZE,SIZE)and x.min()>=0 and x.max()<=1
    return np.stack([geometry(site)@q.ravel()for site,q in zip(SITES,x,strict=True)]).reshape(
                  len(SITES),len(BEARINGS),len(SCALE))


def config():
    return dict(code=sha(Path(__file__)),precomputed=sha(receipt(CLOCKS)),observations=list(CLOCKS),
          clocks=sha(SETUP),sites=list(SITES),scales=list(SCALE),bearings=list(BEARINGS),
          sources=[sha(report(k))for k in CLOCKS],seed=SEED,seeds=list(SEEDS),
          dependencies=[sha(Path(m.__file__))for m in (value_raster,value_mosaic,value_momentary)])


def build():
    tic=monotonic();cfg=config()
    if NOTE.is_file():load();return
    assert not (OUT/'frozen.json').is_file()
    manifest=[read(report(g))['files']for g in CLOCKS]
    clock=parent()
    sample=[]
    for i,cut in enumerate(clock):
        pair=[]
        for g,m in zip(CLOCKS,manifest,strict=True):
            ts=int(cut-g*60);r=m[str(ts)+'.png']
            assert ts+1200<cut
            pair.append(cells(ts,r))
        assert CLOCKS[1]>CLOCKS[0]
        sample.append(movement(pair[1],pair[0]))
    path=NOTE.with_suffix('.npz')
    pack=dict(times=clock,values=np.stack(sample),known=clock-CLOCKS[0]*60+1200)
    if path.exists():
        with np.load(path,allow_pickle=False)as f:
            for k,v in pack.items():np.testing.assert_array_equal(f[k],v)
    else:save_npz(path,**pack)
    publish(NOTE,dict(cfg=cfg,file=sha(path),utc=utc(),n=len(clock),seconds=monotonic()-tic))
    print(utc(),len(clock),round(monotonic()-tic,2))


@lru_cache(1)
def load():
    meta=read(NOTE);path=NOTE.with_suffix('.npz')
    assert meta['cfg']==config()and meta['file']==sha(path)
    with np.load(path,allow_pickle=False)as f:pack=dict(f)
    assert np.all(pack['known']<pack['times'])
    return pack


def scans(t):
    u=data(t);clock=u['times'];d=load()
    ix=np.searchsorted(d['times'],clock).clip(max=len(d['times'])-1)
    ok=(d['times'][ix]==clock)&(u['source']!='support')
    for region in sorted(set(REGIONS)&set(locations(t))):
        name=REGIONS[region];s=list(SITES).index(name)
        for j,sector in enumerate(BEARINGS):
            values=np.where(ok[:,None],d['values'][ix,s,j],np.nan)
            title=f'{name} radar echoes {sector} bearings: change from 150 to 30 minutes before decision'
            spec=brief(SERIES,'IEM N0R',title,sector,NAMES,2,kind='N0R')
            yield record(spec,dict(zip(NAMES,values.T,strict=True)),np.where(ok,d['known'][ix],0))


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()

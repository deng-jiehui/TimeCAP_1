"""Decode the public reflectivity field. All measurements and times precede the issue cutoff."""
from value_mosaic import (ROOT,CLOCKS,SITES,REGIONS,Path,OUT,SETUP,sha,read,publish,digest,utc,monotonic,
               existing,clocks,report,Image,ArgumentParser,os)
from value_data import np,save_npz,lru_cache
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter
from fcntl import flock,LOCK_EX,LOCK_NB
import value_mosaic

# Angular resolution of the public archive. The world files are checked by value_mosaic.
BLOCK=4
SIZE=132
WIDTH=BLOCK*SIZE
RADII=(10,40,100,200)
LEVELS=(10,20,35)
WINDOW=(0,.5,1,1.5)
HERE=ROOT/'field'
CACHE=HERE/'cache'
GRID='N0R'


@lru_cache(None)
def mesh(site):
    lat,lon=SITES[site]
    i=round(100*(50-lat))-WIDTH//2
    j=round(100*(lon+126))-WIDTH//2
    assert i>=0 and j>=0 and i+WIDTH<=2600 and j+WIDTH<=6000
    a=1.112
    b=a*np.cos(np.deg2rad(lat))
    dx=np.arange(j,j+WIDTH)[None,:]*b-b*((126+lon)*100)
    dy=np.arange(i,i+WIDTH)[:,None]*a-a*((50-lat)*100)
    r=np.hypot(dx,dy)
    return (slice(i,i+WIDTH),slice(j,j+WIDTH)),r,dx,dy


def block(x):
    return np.mean(x.reshape(SIZE,BLOCK,SIZE,BLOCK),axis=(1,3),dtype=np.float64)


def observe(image,site):
    cropped,r,east,south=mesh(site)
    raw=image[cropped]
    assert raw.min()>=0 and raw.max()<=22
    # No detection is not a ground truth negative. A footprint without echoes has proximity zero.
    z=(raw.astype(np.int16)-7)*5
    levels=z[None]>=np.array(LEVELS)[:,None,None]
    bag={}
    for radius in RADII:
        centre=r<=radius
        for threshold,mask in zip(LEVELS,levels):
            bag[f'fraction within {radius} km at {threshold} dBZ']=mask[centre].mean()
    # Use mean sub-cell coverage (never nearest-neighbour aliases) to estimate transport.
    cloud=block(np.clip((z.astype(float)-10.)/20.,0.,1.))
    for threshold,mask in zip(LEVELS,levels):
        inner=mask&(r<=RADII[-1])
        bag[f'proximity at {threshold} dBZ']=max(0.,1.-r[inner].min()/RADII[-1]) if inner.any()else 0.
    return bag,cloud


def motion(a,b):
    """Cross-correlation of downsampled intensities inside a fixed footprint. No wrapping across edges."""
    assert a.shape==b.shape==(SIZE,SIZE)
    slow,fast=(gaussian_filter(x,1.)for x in (a,b))
    norm=np.linalg.norm(slow)*np.linalg.norm(fast)
    if norm<1.e-10:return 0.,0.,0.
    v=correlate(fast,slow,mode='full',method='fft')/norm
    u=np.arange(1-SIZE,SIZE)
    distance=np.hypot(u[:,None],u[None,:])
    penalty=np.minimum(1.,distance/42.)**2*.04
    i,j=np.unravel_index(np.argmax(np.where(distance<42,v-penalty,-np.inf)),v.shape)
    quality=np.clip(v[i,j],0.,1.)
    return float(u[i]),float(u[j]),float(quality)


def evolution(a,b,site):
    di,dj,quality=motion(a,b)
    _,_,east,south=mesh(site)
    x=block(np.broadcast_to(east,(WIDTH,WIDTH)))
    y=block(np.broadcast_to(south,(WIDTH,WIDTH)))
    dy=di*(y[1,0]-y[0,0])
    dx=dj*(x[0,1]-x[0,0])
    bag={'tracking score':quality,'displacement km':np.hypot(dx,dy)}
    for radius in (20.,70.):
        # Translate observations by fractions of one observed interval rather than looking up future rasters.
        for k in WINDOW:
            local=(x+k*dx)**2+(y+k*dy)**2<=radius**2
            at=float(b[local].mean()) if local.any() else 0.
            bag[f'advected km {radius} step {k}']=at if k==0 else at*quality
    return bag


def receipt(gaps):return HERE/('_'.join(map(str,gaps))+'.json')


def raw(cut,minutes,manifest):
    ts=cut-minutes*60
    record=manifest[str(ts)+'.png']
    path,rec=existing(ts,'png')
    if not rec:
        assert record['status']=='missing'
        return None
    assert record==rec
    if rec['status']!='ok':return None
    assert rec['modified']<=ts+1200<cut
    dest=CACHE/(str(ts)+'.npz')
    if not dest.exists():
        with Image.open(path)as im:
            grid=np.asarray(im)
            assert grid.shape==(2600,6000)
            views=[observe(grid,name)for name in SITES]
        cards=np.array([list(row.values())for row,field in views])
        fields=np.stack([field for row,field in views])
        save_npz(dest,terms=list(views[0][0]),x=cards,field=fields,code=sha(Path(__file__)),source=rec['sha256'])
    with np.load(dest,allow_pickle=False)as f:
        assert str(f['code'])==sha(Path(__file__)) and str(f['source'])==rec['sha256']
        return dict(f)


def export(gaps):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and list(gaps)in ([CLOCKS[0]],list(CLOCKS))
    start=monotonic()
    dest=receipt(gaps)
    cfg=dict(program=sha(Path(__file__)),reader=sha(Path(value_mosaic.__file__)),seed=None,
             upstream=[sha(report(n))for n in gaps],observations=list(gaps),sites=list(SITES),input=sha(SETUP))
    if dest.exists():
        prev=read(dest)
        assert prev['spec']==cfg and prev['file']==sha(dest.with_suffix('.npz'))
        return
    assert not (OUT/'frozen.json').exists()
    manifest=[read(report(g))['files']for g in gaps]
    clock=clocks()
    fields=[];path=[];steps=[]
    for i,cut in enumerate(clock):
        rows=[raw(cut,g,ref)for g,ref in zip(gaps,manifest)]
        if any(x is None for x in rows):continue
        fields.append(np.stack([x['x']for x in rows],1))
        specs=rows[0]['terms']
        if len(rows)>1:
            moves=[evolution(rows[1]['field'][k],rows[0]['field'][k],s) for k,s in enumerate(SITES)]
            schema=list(moves[0])
            path.append(np.array([list(m.values())for m in moves]))
        steps.append(cut)
        if (i+1)%100==0:print(utc(),list(gaps),i+1,'/',len(clock),round(monotonic()-start,1),flush=True)
    extra=dict(motion=path,detail=schema)if path else {}
    obj=save_npz(dest.with_suffix('.npz'),times=np.array(steps),sites=list(SITES),values=fields,terms=specs,**extra)
    publish(dest,dict(spec=cfg,eligible=len(clock),decoded=len(steps),file=obj,utc=utc(),seconds=monotonic()-start))
    print(utc(),list(gaps),len(steps),len(clock),round(monotonic()-start,1))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--paired',action='store_true')
    parsed=cli.parse_args()
    HERE.mkdir(exist_ok=True,parents=True)
    with (HERE/'decode.lock').open('a+')as guard:
        flock(guard,LOCK_EX|LOCK_NB)
        export(CLOCKS if parsed.paired else CLOCKS[:1])


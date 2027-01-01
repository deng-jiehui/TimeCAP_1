"""Read archived forecast contours as regional areal coverage using their own day-specific legend."""
from value_imprint import (ROOT,SEED,WAIT,DAY,REPORT,DOC,Path,Counter,OUT,MODES,read,sha,publish,
       utc,monotonic,flag,np,code,ink,decode,available,path,configure,target,ArgumentParser)
from value_areal import address,REGIONS
from value_mapfit import SITES
from value_data import save_npz,digest,table,lru_cache
import value_imprint,value_mapfit,value_areal

RADII=(12,24)
FLOORS=(.01,.10,.25,.50)
NAME='regional precipitation outlook'
SERIES=('WPC QPF','HPC QPF')
WORDING=tuple('coverage within '+str(r)+' grid cells for at least '+str(x)+' inch'for r in RADII for x in FLOORS)
GRID=ROOT/'fields'
DARK='4385fb6045cb'


def legend(image):
    # Palette indices are not portable across archived versions. The first four thresholds are
    # identical on the old and new legend; verify their printed labels before interpreting colors.
    if code(ink(image[334:532,9:56]))[:12]!=DARK:return
    y=np.flatnonzero(ink(image[247:539,8]))+247
    if len(y)!=20 or not (np.isin(np.diff(y),[14,15])).all():return
    levels=image[((y[1:]+y[:-1])//2)[::-1],8]
    if len(np.unique(levels,axis=0))!=19 or np.any(levels[0]!=255):return
    return levels


@lru_cache(None)
def patches():
    geo=read(REPORT)
    assert geo['code']==sha(Path(value_mapfit.__file__))and RADII[0]>=geo['min_radius']
    out={}
    for city in SITES:
        x,y=geo['probes'][city]['point']
        sx,sy=round(x),round(y)
        yy,xx=np.mgrid[sy-25:sy+26,sx-25:sx+26]
        assert xx.min()>56 and xx.max()<750 and yy.max()<456
        distance=np.hypot(xx-x,yy-y)
        out[city]=(yy,xx,tuple(distance<=r for r in RADII))
    return out


def coverage(a,colors):
    # Never treat a border, city label, printer mark, or an unknown color as no precipitation.
    out=[]
    for city,(yy,xx,radii) in patches().items():
        center=a[yy,xx]
        key=np.full(center.shape[:2],-1,int)
        for i,color in enumerate(colors):
            key[np.all(center==color,axis=-1)]=i
        counts=[]
        for region in radii:
            valid=region&(key!=-1)
            if valid.sum()<.65*region.sum():return
            counts.extend(np.mean(key[valid]>=i)for i in range(1,1+len(FLOORS)))
        out.append(counts)
    return np.asarray(out)


def names(mode):return GRID/(mode+'.json')


def settings(mode):
    return dict(specimen=sha(DOC),index=sha(flag(mode)),geo=sha(REPORT),cells=list(RADII),legend=list(FLOORS),
               seed=SEED,software=[sha(Path(m.__file__))for m in (value_mapfit,value_imprint,value_areal)],
               code=sha(Path(__file__)),wait=WAIT)


def process(mode):
    tick=monotonic()
    letters=configure()
    f=names(mode)
    cfg=settings(mode)
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    book=read(flag(mode))
    scans=[];values=[];summary=Counter()
    for (start,h),r in zip(target(mode),book['items'],strict=True):
        assert (r['start'],r['horizon'],r['url'])==(start,h,address(start,h))
        state=r['status']
        if state=='archived':
            rgb=available(path(start,h))
            published=decode(rgb,start,h,letters)
            colors=legend(rgb)
            if published is None:state='unverified clock'
            elif colors is None:state='unrecognized legend'
            else:
                coverage_=coverage(rgb,colors)
                if coverage_ is None:state='obscured'
                else:
                    assert published+WAIT<start-(h-1)*DAY
                    assert np.isfinite(coverage_).all()and 0<=np.min(coverage_)<=np.max(coverage_)<=1.
                    scans.append((start,h,published))
                    values.append(coverage_)
                    state='verified'
        summary[state]+=1
        if sum(summary.values())%160==0:print(utc(),mode,dict(summary))
    stamp=save_npz(f.with_suffix('.npz'),index=np.asarray(scans),terms=WORDING,data=np.stack(values),
                                        cities=list(SITES))
    print(utc(),mode,dict(summary))
    publish(f,dict(spec=cfg,sha=stamp,summary=dict(summary),seconds=monotonic()-tick,utc=utc()))


@lru_cache(None)
def observed(mode):
    f=names(mode)
    record=read(f)
    product=f.with_suffix('.npz')
    assert record['spec']==settings(mode)and sha(product)==record['sha']
    with np.load(product,allow_pickle=False)as p:
        assert list(p['cities'])==list(SITES) and list(p['terms'])==list(WORDING)
        return {(int(ts),int(h)):dict(issued=int(at),url=address(int(ts),int(h)),ts=int(at)+WAIT,
          values=x,validity=(int(ts),int(ts)+DAY)) for (ts,h,at),x in zip(p['index'],p['data'],strict=True)}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=MODES)
    process(p.parse_args().mode)

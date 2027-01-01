"""Georeference a fixed raster grid by state outlines only. Never fit against rainfall observations."""
from value_areal import (CACHE,ROOT,Path,STORE,sha,ENDPOINT,SESSION,save,utc,monotonic,publish,
       hashkey,Image,BytesIO,read,OUT,REGIONS,TASKS,SEED,digest)
from value_mosaic import SITES
from zipfile import ZipFile
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from struct import unpack_from
import numpy as np

LAND='ne_50m_admin_1_states_provinces'
FOLDER=CACHE/'scratch'/'wpc'
ORIGIN='https://naturalearth.s3.amazonaws.com/50m_cultural/'+LAND+'.zip'
FINGER='61f79e6705e62a55d6bcf698394295a589af5e24a4b2684c6519dd35c1300bf6'
NAME=FOLDER/(LAND+'.zip')
REPORT=ROOT/'projection.json'
CENTER=-96.
HOLDOUT=40.
# Rough control points in degrees and pixels. Independent of any forecast category.
ANCHOR=((-120.,42.,134.,159.),(-114.04,42.,196.,180.),(-109.05,37.,233.,270.),
  (-103.,36.5,307.,289.),(-102.05,40.,324.,222.),(-102.05,37.,320.,283.),
  (-104.05,45.,316.,106.),(-104.05,41.,303.,219.),(-97.23,49.,345.,10.),
  (-124.2,42.,92.,141.),(-94.62,37.,410.,285.),(-87.53,41.76,494.,179.))


def obtain():
    if not NAME.exists():
        r=SESSION.get(ORIGIN,timeout=(9,25),allow_redirects=False)
        assert r.status_code==200 and hashkey(r.content)==FINGER
        save(NAME,r.content)
    assert sha(NAME)==FINGER


def border():
    """Read only public US state polygon vertices and interpolate closely spaced outline points."""
    obtain()
    with ZipFile(NAME)as z:
        raw=z.read(LAND+'.shp')
        header=z.read(LAND+'.dbf')
    n,start,width=unpack_from('<IHH',header,4)
    assert (n,start,width)==(294,3905,2308) and unpack_from('<i',raw,32)[0]==5
    cursor=100
    for j in range(n):
        index,size=unpack_from('>ii',raw,cursor)
        assert index==j+1
        pos=cursor+8;cursor=pos+2*size
        i=start+width*j
        if header[i+650:i+653]!=b'USA':continue
        _,x0,y0,x1,y1,num,points=unpack_from('<i4d2i',raw,pos)
        if x1<-125 or x0>-66 or y0>50 or y1<24:continue
        pos+=44
        k=np.r_[np.frombuffer(raw,'<i4',num,pos),points]
        coords=np.frombuffer(raw,'<f8',2*points,pos+4*num).reshape(-1,2)
        for a,b in zip(k[:-1],k[1:]):
            for u,v in zip(coords[a:b-1],coords[a+1:b]):
                if np.max(abs(u-v))>5.:continue
                count=max(1,int(np.ceil(np.linalg.norm(u-v)/.05)))
                yield u+(v-u)*(np.arange(count)[:,None]/count)
    assert cursor==len(raw)


def point(longlat,cfg):
    """General spherical conformal cone including the stereographic limit."""
    lon,lat=longlat.T
    n,k,rotation,x0,y0,aspect=cfg
    v=np.deg2rad(lat)
    delta=(np.deg2rad(lon-CENTER)*n)+rotation
    radius=(np.tan(np.pi*.25-v*.5)/np.tan(np.pi*.25-np.deg2rad(39.)*.5))**n
    return np.column_stack([x0+k*radius*np.sin(delta),y0+aspect*k*(radius*np.cos(delta)-1.)])


def locate(cfg):
    return point(np.array([[b,a]for a,b in SITES.values()]),cfg)


def state_lines(files):
    masks=[]
    for path in files:
        with Image.open(path) as im:
            mask=np.max(np.asarray(im.convert('RGB')),axis=-1)==0
            assert mask.shape==(562,750)
            masks.append(mask)
    mask=np.logical_and.reduce(masks)
    mask[457:524,:307]=False
    mask[:,0:70]=False
    mask[469:,667:]=False
    return np.column_stack(np.where(mask))[:,::-1].astype(float)


def seed():
    ref=np.array(ANCHOR)
    scale=960.
    init=[.78,scale,0.,385.,246.,1.]
    return least_squares(lambda p:np.r_[(point(ref[:,:2],p)-ref[:,2:]).ravel(),
                          (p[5]-1.)*300,p[2]*80],init,loss='soft_l1',f_scale=4.,
              bounds=([.3,600,-.11,250,160,.97],[1.1,2500,.11,490,310,1.03])).x


def align(points,ink):
    nearest=cKDTree(ink)
    target=seed()
    print('initial',target,locate(target))
    for width in (9.,6.,4.,2.,1.,.6):
        for i in range(30):
            xy=point(points,target)
            dist,j=nearest.query(xy)
            good=dist<width*2.5
            u=points[good]
            v=ink[j[good]]
            weights=(1.+(dist[good,None]/width)**2)**(-.5)
            def residual(p):return np.r_[((point(u,p)-v)*weights).ravel(),(p[5]-1.)*240.]
            model=least_squares(residual,target,max_nfev=4)
            change=np.max(abs(point(u,target)-point(u,model.x)))
            target=model.x
            if change<.002:break
        print(width,i,np.round(target,5),np.percentile(dist,[25,50,75,95]))
    return target


def solve(files):
    grid=state_lines(files)
    raw=np.vstack(list(border()))
    coords=np.unique(np.round(raw,3),axis=0)
    initial=point(coords,seed())
    separation=np.linalg.norm(initial[:,None]-locate(seed())[None],axis=2).min(1)
    local=separation<HOLDOUT
    interior=(initial[:,0]>80)&(initial[:,1]>18)&(initial[:,1]<456)
    sample=coords[interior&~local]
    fit=align(sample[::3],grid)
    marker=locate(fit)
    print('cities',marker)
    near=cKDTree(grid)
    result={}
    for name,center in zip(SITES,marker):
        check=np.linalg.norm(point(coords,fit)-center,axis=1)<30.
        dist,_=near.query(point(coords[check],fit))
        print(name,len(dist),np.round(np.percentile(dist,[25,50,75,90]),3))
        depicted=grid[np.linalg.norm(grid-center,axis=1)<30.]
        back,_=cKDTree(point(coords,fit)).query(depicted)
        # A reference polygon can include narrow estuaries omitted on the operational map.
        # Retain the failed fine-scale check. Only use regional coverage for such a grid.
        p90=float(np.quantile(dist,.90))
        result[name]=dict(n=len(dist),point=center.tolist(),median=float(np.median(dist)),
                    p90=p90,drawn_n=len(back),drawn_p90=float(np.quantile(back,.90)),fine=bool(p90<4.))
    return fit,result


def freeze():
    tic=monotonic()
    if REPORT.exists():
        assert read(REPORT)['code']==sha(Path(__file__))
        return
    assert not (OUT/'frozen.json').exists()
    frames=sorted(STORE.glob('fill_94qwbg_20121*gif'))+sorted(STORE.glob('fill_94qwbg_201301*gif'))
    files=frames[:12]
    assert len(files)==12
    for path in files:assert sha(path)==read(path.with_suffix('.json'))['sha']
    projection,tests=solve(files)
    assert max(r['median'] for r in tests.values())<1.5
    assert max(r['drawn_p90'] for r in tests.values())<1.5
    radius=2 if all(r['fine']for r in tests.values())else 12
    assert max(r['p90']for r in tests.values())<radius/2.
    print('smallest allowed footprint',radius,'pixels')
    publish(REPORT,dict(code=sha(Path(__file__)),source=ORIGIN,assets=FINGER,seed=SEED,min_radius=radius,
          images={k.name:sha(k)for k in files},probes=tests,parameters=projection.tolist(),
          utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':freeze()

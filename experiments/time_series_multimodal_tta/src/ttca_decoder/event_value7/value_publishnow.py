"""A new document since the previous forecast, or a previously announced event due in this window."""
from value_meaningbank import (CACHE,ROOT,OUT,EARLY,TRAIN,CLOSE,STARTS,SEED,SEEDS,TASKS,SETUP,
    DAY,monotonic,utc,Path,sha,digest,np,data,load,labels,publish,save_npz,
    table,ArgumentParser,lru_cache,signature,clean,read,lookup,normalize,heading,informative,META,vi,
    storage,boundaries,added,calendar,state,text,Counter,defaultdict,DIM)
from value_bodyheader import format_ as header
from value_purchaseschedule import RECEIPT as BILL,plan,load as schedules
from value_entrant import STAMP
import value_purchaseschedule,value_meaningbank,value_bodyheader

HOME=ROOT/'newissues'
VAULT=CACHE/'verbatim/newissues'
PLANNED='scheduled'
TODAY='fresh'
SCHEDULED='active'
CAUSES=(TODAY,SCHEDULED)
ANNOUNCED='announced_table'
RECENT='dated_notes_'
TOL=1.e-5


def period(then,now,timestamps):
    assert then<now
    return (timestamps>=then)&(timestamps<now)


def grouped(owner,ix):
    if not len(ix):return
    order=ix[np.argsort(owner[ix],kind='stable')]
    cuts=np.flatnonzero(np.r_[True,np.diff(owner[order])!=0,True])
    for j,k in zip(cuts,cuts[1:]):yield int(owner[order[j]]),order[j:k]


def summarize(v):
    assert len(v)>0 and np.isfinite(v).all()
    return normalize(np.mean(v.astype(float),axis=0)).astype(np.float32)


def card(r,observations):
    assert observations
    return clean(r['issuer']+'. '+r['title']+'. Advance schedule issued '+r['day']+'. '+
         ' '.join('The planned '+e['event']+' date in Japan is '+e['date']+'.'for e in observations))


def marker(s):return HOME/s/'list.json'


def params(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),script=sha(Path(__file__)),index=sha(labels(s)),
         approvals=sha(STAMP),setup=sha(SETUP),schedule=sha(BILL),schedule_code=sha(Path(value_purchaseschedule.__file__)),
         input=sha(Path(value_meaningbank.__file__)),formatting=sha(Path(value_bodyheader.__file__)),
         key='one normalized mean per document; unique body segments inside an issue')


def identifier():
    return boundaries()[1]+len(added()['rows'])


def available(t,s):
    z=state(t,s);d=load(s);prior=data(t)
    if t not in informative():return
    ptr,ix=calendar(t,s)
    extra=schedules()
    for i,q in enumerate(z['ix']):
        now=int(z['times'][i])
        assert int(prior['times'][q])==now and q>0
        before=int(prior['times'][q-1])
        assert 0<before<now
        loc=ix[ptr[i]:ptr[i+1]]
        for owner,x in grouped(d['owner'],loc[period(before,now,d['time'][loc])]):
            j=x[0];a=int(d['time'][j])
            assert before<=a<now and (d['time'][x]==a).all()
            yield i,owner,a,str(d['groups'][j]),str(d['publisher'][j]),x,''
        w,events=plan(extra,now,int(z['start'][i]),int(z['end'][i]))
        if events:
            r=extra[w]
            assert int(r['release'])<now
            yield i,identifier()+w,int(r['release']),PLANNED,r['issuer'],np.empty(0,int),card(r,events)


def label(s):return META/(RECENT+s+'.json')


def pack(t,s):
    z=state(t,s)
    doc=[];seen=Counter();views=[];ptr=[0]
    for i,owner,ts,kind,agent,indices,note in available(t,s):
        special=kind==PLANNED;assert special==bool(note)
        title=schedules()[owner-identifier()]['title']if special else heading(owner)
        views.append(header(ts,agent,title))
        if note:views.append(note)
        doc.append(dict(id=owner,at=i,time=ts,kind=kind,issuer=agent,after=signature(views[-1])if note else '',
               head=signature(header(ts,agent,title)),pieces=len(indices)))
        seen[i]+=1
    for i in range(len(z['ix'])):ptr.append(ptr[-1]+seen[i])
    return dict(ids=digest(z['ids'].tolist()),rows=doc,ptr=ptr),views


def create(s):
    tic=monotonic();cfg=params(s);f=marker(s)
    if f.exists():assert read(f)['spec']==cfg;return
    details={};report=[];texts={}
    for t in TASKS:
        a,news=pack(t,s)
        for v in news:texts.setdefault(signature(v),v)
        g=Counter(r['kind']for r in a['rows'])
        for version in CAUSES:
            hrs=defaultdict(list)
            for r in a['rows']:
                if version==TODAY and r['kind']==PLANNED:continue
                hrs[r['at']].append(r['id'])
            assert all(len(v)==len(set(v))for v in hrs.values())
            report.append(dict(task=t,stage=s,arm=version,n=len(a['ptr'])-1,available=len(hrs),
                   ids=sum(len(u)for u in hrs.values()),notes=g[PLANNED] if version!=TODAY else 0))
        details[t]=a
        print(utc(),s,t,len(a['rows']),len(hrs),g[PLANNED],round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,tasks=details,terms=texts,table=table(f.with_suffix('.csv'),report),
                   utc=utc(),seconds=monotonic()-tic))


@lru_cache(4)
def catalog(s):
    p=marker(s);x=read(p)
    assert x['spec']==params(s)and x['table']==sha(p.with_suffix('.csv'))
    assert all(signature(v)==k for k,v in x['terms'].items())
    return x


def setting(s):return dict(task=s,source=sha(marker(s)),policy=params(s),encoder=vi.EMB.name)


def embed(s,gpu):
    # After the physical check, vi checks the visible RTX 3090 UUID (physical 0->logical 2, 1->3).
    x=catalog(s)
    with storage():vi.ingest(RECENT+s,x['terms'].values(),gpu,setting(s))


def receipt(s):return HOME/s/'complete.json'


def matrices(t,s,special):
    z=state(t,s);d=load(s);pack_=catalog(s)['tasks'][t]
    n=len(pack_['rows']);p=len(z['ids'])
    full=np.zeros((n,DIM),np.float32);title=np.zeros_like(full)
    assert pack_['ids']==digest(z['ids'].tolist())
    count=0
    first=np.asarray(pack_['ptr'])
    assert len(first)==p+1 and first[0]==0 and first[-1]==n and min(np.diff(first))>=0
    for h,(i,owner,ts,kind,agent,ix,note) in enumerate(available(t,s)):
        r=pack_['rows'][h]
        assert (r['id'],r['at'],r['time'],r['kind'],r['issuer'])==(owner,i,ts,kind,agent)
        assert first[i]<=h<first[i+1] and ts<z['times'][i]
        title[h]=special[r['head']]
        if note:
            assert signature(note)==r['after'] and kind==PLANNED
            full[h]=special[r['after']]
        else:
            u=np.unique(d['keys'][ix]);full[h]=summarize(d['X'][u])
        count+=1
    assert count==n
    for a in (full,title):np.testing.assert_allclose(np.linalg.norm(a,axis=-1),1.,atol=.003)
    return dict(X=full,header=title,first=first,ix=z['ix'],cut=z['times'],
           owner=np.array([r['id']for r in pack_['rows']],np.int64),
           when=np.array([r['time']for r in pack_['rows']],np.int64),
           planned=np.array([r['kind']==PLANNED for r in pack_['rows']],bool))


def file_(s,t):return VAULT/s/(t+'.npz')


def confirm(s):
    assert read(label(s))['spec']['training']==setting(s)
    return dict(source=sha(marker(s)),supplies=sha(label(s)),proposal=params(s))


def compile_(s):
    tic=monotonic();cfg=confirm(s);f=receipt(s)
    if f.exists():assert read(f)['spec']==cfg;return
    with storage():vec=vi.check_vectors(catalog(s)['terms'].values(),label(s))
    files={}
    for t in TASKS:
        dest=file_(s,t);ref=f.parent/(t+'.json')
        if not ref.is_file():
            x=matrices(t,s,vec)
            if dest.exists():
                with np.load(dest,allow_pickle=False)as old:
                    for k,v in x.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(dest,**x)
            publish(ref,dict(spec=cfg,digest=sha(dest)))
        a=read(ref);assert a['spec']==cfg and a['digest']==sha(dest)
        files[t]=sha(ref)
        print(utc(),t,s,round(monotonic()-tic,2),flush=True)
    publish(f,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(15)
def volume(t,s):
    f=receipt(s);ref=f.parent/(t+'.json');dest=file_(s,t)
    x=read(f);assert x['spec']==confirm(s)and x['files'][t]==sha(ref)
    assert read(ref)['digest']==sha(dest)
    with np.load(dest,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STARTS);p.add_argument('step',choices=('list','embed','pack'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='list':create(a.stage)
    elif a.step=='embed':embed(a.stage,a.physical)
    else:compile_(a.stage)

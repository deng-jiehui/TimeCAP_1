"""As-of measurements from a single bulletin, with dated sources for revisions to previously public numbers."""
from value_clinicissues import (LEDGER,issues,latest,date,STEP,code)
from value_peerfeeds import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,COVERAGE,OUTPUT,PRIVATE,
    POINT,AREA,SECTORS,REPORTS,sources,clock,paths,save_data,load,marker,check)
import value_peerfeeds,value_clinicarchive,value_clinicissues
CLINIC='clinical'
REGISTER='US clinical laboratories'
TITLE='United States weekly clinical laboratory influenza surveillance bulletin'
MEASURES=('influenza specimen positive percent for week ending',
          'influenza percent positive one week earlier in this table',
          'one week change in influenza percent positive',
          'four week average of influenza specimen positive percentages',
          'four week influenza positive percent weighted by number tested',
          'one week change in number of clinical laboratory tests',
          'influenza A positive percent this week',
          'influenza B positive percent this week',
          'influenza percent positive revision for the preceding week',
          'change in number tested for the preceding week since its first report')

def values(editions,cut,lag):
    current=latest(editions,cut,lag)
    if current is None:return
    d=date.fromisoformat(current['day']);first=current['values'][0]
    v={x['week']:x for x in current['values']}
    seq=[v.get(str(d-i*STEP))for i in range(4)]
    assert seq[0]==first
    x=np.full(len(MEASURES),np.nan);a=first['percent']
    x[0],x[6],x[7]=a,first['x'],first['y']
    prev=None
    if seq[1]is not None:
        y=seq[1]
        x[1]=y['percent'];x[2]=a-x[1];x[5]=first['tests']-y['tests']
        old=[u for u in editions if u['available']<current['available']and u['day']==y['week']]
        if len(old)==1:
            prev=old[0]
            prior=prev['values'][0]
            assert prior['week']==y['week']and prev['available']+lag<cut
            x[8]=y['percent']-prior['percent'];x[9]=y['tests']-prior['tests']
    if all(seq):
        x[3]=np.mean([u['percent']for u in seq])
        x[4]=100*sum(u['a']+u['b']for u in seq)/sum(u['tests']for u in seq)
    row=dict(cut=int(cut),current=current['content'],day=str(d),available=current['available']+lag,
          keys=[u['id']for u in seq if u],edition=current['url'],old=prev['content']if prev else '',
          previous=prev['url']if prev else '',earlier=prev['available']+lag if prev else 0)
    return x,row


def cfg():
    return dict(owner=sha(Path(__file__)),seed=SEED,inputs=sha(SETUP),source=sha(LEDGER),
         delay=list(COVERAGE),fields=list(MEASURES),count=4,
         modules=[sha(Path(v.__file__))for v in (value_clinicissues,value_clinicarchive,value_peerfeeds)])


def key(t,lag):return CLINIC+'_'+t+'_'+str(lag)


def facts(t,lag):
    assert REPORTS in sources(t)
    d=clock(t);n=len(d['times']);m=len(MEASURES)
    x=np.full((n,1,m),np.nan)
    when=np.zeros((n,1),int);evidence=when.copy();rows=[]
    for j,cut in enumerate(d['times']):
        step=values(issues(),cut,lag)
        if step is None:continue
        val,entry=step;x[j,0]=val
        rows.append(dict(entry,slot=j))
        evidence[j,0]=len(rows)
        when[j,0]=entry['available']
        assert entry['earlier']<entry['available']<cut
    raw=dict(**d,when=when,evidence=evidence,keys=np.asarray([REGISTER]),names=np.asarray([TITLE]),
         first=np.array([min(r['available']for r in rows)]),central=np.zeros(1,bool),
         span=np.isfinite(x).astype(int),x=x,quantity=list(MEASURES))
    check(d,raw)
    return raw,rows


def build():
    tic=monotonic();c=cfg();f=marker(CLINIC)
    summary=[];files={}
    for t in TASKS:
        if REPORTS not in sources(t):continue
        for lag in COVERAGE:
            v=key(t,lag);p,_,_=paths(v)
            if not p.exists():
                a,rows=facts(t,lag)
                stats=dict(task=t,lag=lag,n=len(a['x']),present=len(rows),editions=len({r['current']for r in rows}),
                    four=int(np.isfinite(a['x'][:,0,3]).sum()),prior=int(np.isfinite(a['x'][:,0,8]).sum()))
                publish(p,dict(save_data(v,c,a,rows),stats=stats))
            load(v,c)
            summary.append(read(p)['stats']);files[v]=sha(p)
            print(utc(),summary[-1],flush=True)
    if not f.exists():
        publish(f,dict(cfg=c,files=files,table=table(f.with_suffix('.csv'),summary),
                utc=utc(),seconds=monotonic()-tic))
    u=read(f);assert u['cfg']==c and u['files']==files and u['table']==sha(f.with_suffix('.csv'))


def access(t,lag=0):
    assert lag in COVERAGE
    f=marker(CLINIC);key_=key(t,lag);m=read(f)
    assert m['cfg']==cfg()and m['files'][key_]==sha(paths(key_)[0])and m['table']==sha(f.with_suffix('.csv'))
    a=load(key_,cfg());check(clock(t),a)
    return a


if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args()
    build()

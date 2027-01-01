"""Serve the actual settlement requested by the search, with no synthetic continuous contract."""
from value_sgxsource import (DIR,AREA,DONE,SEED,SEEDS,sha,read,Path,publish,table,digest,utc,monotonic,
     ArgumentParser,contents,calendar,MOMFILE,visible,validate,date,datetime,timedelta,COLUMNS)
from value_data import TASKS,np,DAY,Counter,defaultdict,save_npz,lru_cache,data
from value_changebank import EARLY,TRAIN,CLOSE,FITSTAGES,PHASES,state,informative
from value_evidencepower import (ENOUGH,sequence,batches,transfer,report,UNIT,MAXIMUM,PENALTY,REGULARIZATION)
import value_sgxsource,value_evidencepower

SYMBOL='NK'
PRODUCT='SGX Yen Nikkei 225 Index Futures'
HEADING=PRODUCT+' daily settlement price, session prices, volume and open interest'
CAP=7*DAY
FIELDS=('open','high','low','close','settle','volume','interest')
MONTHS='FGHJKMNQUVXZ'
SUMMARY=AREA/'sessions.json'
STUDY=AREA/'training.json'
LAGS=(0,DAY)
LEVEL='settlement'
DELTA='return'
EXTREME='trading'
ACTIVITY='positions'
RECENCY='publication'
CONDITION='premium'
VIEWS=(LEVEL,DELTA,EXTREME,ACTIVITY,RECENCY,CONDITION)


def parse(row):
    if row[1]!=SYMBOL:return None
    try:
        month=int(row[2]);year=int(row[3])
        if not (1<=month<=12):return None
        contract=SYMBOL+MONTHS[month-1]+str(year)[-2:]
        if row[-1]!=contract:return None
        values=np.array(row[4:-1],float)
        if len(values)!=len(FIELDS)or not np.all(np.isfinite(values)):return None
        o,h,l,c,s,v,i=values
        if min(o,h,l,c,s,v)<=0 or i<0:return None
        if l>min(o,h,c)or h<max(o,l,c):return None
        return dict(series=contract,month=month,year=year,**dict(zip(FIELDS,map(float,values))))
    except (ValueError,IndexError):return None


def inspect(item,days):
    d,info,rows=contents((DIR/item['file']).read_bytes())
    assert str(d)==item['day']and visible(d,info.date_time,days)==item['available']
    found=defaultdict(list);filtered=Counter()
    for r in rows:
        if r[1]!=SYMBOL:continue
        a=parse(r)
        if a is None:filtered['invalid_or_not_traded']+=1
        else:found[a['series']].append(a)
    series={k:v[0]for k,v in found.items()if len(v)==1}
    filtered['duplicate']=sum(len(v)for v in found.values()if len(v)>1)
    assert sum(filtered.values())+len(series)==item['matches']
    return dict(id=item['id'],day=item['day'],time=item['available'],source=item['link'],series=series,
               invalid=dict(filtered),count=item['matches'])


def peak(series):
    if not series:return None
    size=max(r['volume']for r in series.values())
    choices=[k for k,v in series.items()if v['volume']==size]
    return choices[0]if len(choices)==1 else None


def summarize():
    tic=monotonic();cfg=setup()
    if SUMMARY.exists():sessions();return
    rows=[];reasons=Counter();calendar_=calendar(read(MOMFILE))
    for item in validate():
        if item['status']!='present':continue
        r=inspect(item,calendar_)
        assert not rows or rows[-1]['day']<r['day']
        rows.append(r);reasons.update(r['invalid'])
    records=[dict(id=x['id'],day=x['day'],time=x['time'],rows=x['count'],usable=len(x['series']),
                  contract=peak(x['series']))for x in rows]
    publish(SUMMARY,dict(spec=cfg,digest=digest(rows),rows=rows,rejected=dict(reasons),
        audit=table(SUMMARY.with_suffix('.csv'),records),utc=utc(),seconds=monotonic()-tic))
    print(utc(),len(rows),'files',sum(a['rows']for a in records),'entries',sum(a['usable']for a in records),
            'usable',dict(reasons))


def setup():
    return dict(program=sha(Path(__file__)),files=sha(DONE),seed=SEED,seeds=list(SEEDS),symbol=SYMBOL,
        lags=list(LAGS),maximum_age=CAP,loader=sha(Path(value_sgxsource.__file__)))


@lru_cache(1)
def sessions():
    d=read(SUMMARY)
    assert d['spec']==setup()and d['digest']==digest(d['rows'])and d['audit']==sha(SUMMARY.with_suffix('.csv'))
    return d['rows']


def match(book,cut,lag,floor=0):
    # Select the latest *available* named session first. Never use a later posting even to pick a month.
    idx=next((k for k in range(len(book)-1,-1,-1)if book[k]['time']+lag<cut),-1)
    if idx<1:return None
    prev,cur=book[idx-1:idx+1]
    if cur['id']!=prev['id']+1:return None
    t=cur['time']+lag;earlier=prev['time']+lag
    if t<floor or not cut-CAP<=earlier<t<cut:return None
    name=peak(cur['series'])
    if name is None or name not in prev['series']:return None
    x=prev['series'][name];y=cur['series'][name]
    assert x['series']==y['series'] and (x['year'],x['month'])==(y['year'],y['month'])
    return dict(old=earlier,time=t,first=prev['id'],last=cur['id'],current=cur['day'],previous=prev['day'],
           contract=name,left=x,right=y)


def features(pair,cut):
    a,b=pair['left'],pair['right']
    def log(k):return np.log(b[k]/a[k])
    f=dict(settlement=[np.log(b['settle'])],**{'return':[log('settle')]},
        trading=[np.log(b['close']/b['open']),np.log(b['high']/b['low'])],
        positions=[log('volume'),np.log1p(b['interest'])-np.log1p(a['interest'])],
        publication=[(cut-pair['time'])/DAY,(pair['time']-pair['old'])/DAY],
        premium=[np.log(b['close']/b['settle'])])
    assert tuple(f)==VIEWS and np.isfinite(np.concatenate(list(f.values()))).all()
    return f


def snapshot(t,s,lag):
    z=state(t,s)
    earlier=data(t)['times'][z['ix']-1]
    assert np.all(z['ix']>0)and np.all(earlier<=z['times'])
    return [match(sessions(),int(cut),lag,int(lo))for cut,lo in zip(z['times'],earlier)]


def profile(t):
    if t not in informative():return [],[]
    z,pre,late,ids,p,y,ends=sequence(t)
    cuts=np.r_[state(t,EARLY)['times'][pre],z['times'][late]]
    data_=[];trace=[]
    for lag in LAGS:
        first=snapshot(t,EARLY,lag);last=snapshot(t,TRAIN,lag)
        offered=[first[i]for i in pre]+[last[i]for i in late]
        usable=np.asarray([d is not None for d in offered])
        count=int(usable[:len(pre)].sum())
        seen=len(set(d['last']for d in offered if d))
        trace.append(dict(task=t,lag=lag,practice=count,fit=int(usable[len(pre):].sum()),distinct=seen))
        if count<ENOUGH:continue
        bydate={i:features(offered[i],cuts[i])for i in np.flatnonzero(usable)}
        for view in VIEWS:
            x=np.full((len(cuts),len(next(iter(bydate.values()))[view])),np.nan)
            for i,q in bydate.items():x[i]=q[view]
            effect=np.concatenate([transfer(p,y,x,a,b,True)for a,b in batches(z,pre,late,ends)])
            data_.extend(report(t,z,pre,late,y,dict(view=view,delay=lag),usable,effect))
    return data_,trace


def diagnose():
    tic=monotonic()
    cfg=setup()|dict(archive=sha(SUMMARY),algorithm=sha(Path(value_evidencepower.__file__)),cap=MAXIMUM,
           penalty=PENALTY,controls=REGULARIZATION,step=UNIT,minimum=ENOUGH)
    if STUDY.exists():assert read(STUDY)['spec']==cfg;return
    rows=[];audit=[]
    for t in TASKS:
        r,q=profile(t);rows+=r;audit+=q
        print(utc(),t,len(r)//3,round(monotonic()-tic,1),flush=True)
    publish(STUDY,dict(spec=cfg,metrics=table(STUDY.with_suffix('.csv'),rows),
            coverage=table(AREA/'coverage.csv',audit),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('lock','diagnose'))
    if p.parse_args().step=='lock':summarize()
    else:diagnose()

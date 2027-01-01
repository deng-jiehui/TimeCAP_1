"""Only announced totals with a same-day archive update. No prices or subsequent settlement data."""
from value_nydesk import (CACHE,OUT,sha,Path,read,digest,utc,monotonic,publish,table,ArgumentParser,SEED,SEEDS,
       DIRECTORY,BILL,POINTS,inventory,date,timedelta)
from value_data import TASKS,SETUP,Counter,defaultdict,np,save_npz,lru_cache,DAY
from value_changebank import EARLY,TRAIN,CLOSE,FITSTAGES,PHASES,state,informative
from value_evidencepower import (ENOUGH,sequence,batches,transfer,report,UNIT,MAXIMUM,PENALTY,REGULARIZATION)
from datetime import datetime
from zoneinfo import ZoneInfo
import value_nydesk,value_evidencepower

CLOCK=ZoneInfo('America/New_York')
SAFETY=3600
FRESHNESS=14*DAY
ROOT=DIRECTORY/'timed'
SUMMARY=ROOT/'complete.json'
ESTIMATE=ROOT/'historical.json'
JOINS={'rp':('totalAmtSubmitted','totalAmtAccepted'),
      'tsy':('totalParAmtSubmitted','totalParAmtAccepted'),
      'ambs':('totalAmtSubmittedPar','totalAmtAcceptedPar'),
      'seclending':('totalParAmtSubmitted','totalParAmtAccepted')}
SOURCE={'rp':'Repo operations','tsy':'Treasury securities operations',
      'ambs':'Agency mortgage backed securities operations','seclending':'Securities lending operations'}
LAGS=(0,DAY)
VALUE='totals'
SHIFT='shift'
TIME='clock'
VIEWS=(VALUE,SHIFT,TIME)


def availability(day,clock,last):
    if len(day)!=10 or not clock or not last or last[:10]!=day:return None
    close=datetime.strptime(day+' '+clock,'%Y-%m-%d %H:%M').replace(tzinfo=CLOCK)
    update=datetime.strptime(last,'%Y-%m-%d %H:%M:%S').replace(tzinfo=CLOCK)
    if update<close:return None
    return int(update.timestamp())+SAFETY


def parse(meta,r):
    s=meta['service'];kind=r['operationType'];reference=r['operationDate']
    if r.get('auctionStatus')!='Results':return None,'not results'
    if s=='seclending'and kind!='Securities Lending':return None,'extension'
    if s=='ambs'and kind!='Outright TBA Purchase':return None,'nonstandard'
    ts=availability(reference,r.get('closeTime'),r.get('lastUpdated'))
    if ts is None:return None,'timing'
    offer,accepted=JOINS[s]
    if any(r.get(k)in (None,'')for k in (offer,accepted)):return None,'incomplete'
    x,y=int(r[offer]),int(r[accepted])
    if not (0<=y<=x):return None,'totals'
    key=' '.join([kind,r.get('term','')]).strip()
    head='Federal Reserve Bank of New York. '+SOURCE[s]+'. '+key+'.'
    body=head+' Amount submitted '+str(x)+' USD. Amount accepted '+str(y)+' USD.'
    return dict(service=s,url=meta['source'],ref=r['operationId'],family=key,day=reference,
            close=r['closeTime'],updated=r['lastUpdated'],time=ts,submitted=x,accepted=y,
            heading=head,summary=body),'included'


def setup():
    return dict(program=sha(Path(__file__)),source=sha(BILL),columns={k:list(v)for k,v in JOINS.items()},zone=str(CLOCK),delay=SAFETY,
       seeds=list(SEEDS),seed=SEED,code=sha(Path(value_nydesk.__file__)),scope=sha(SETUP),lag=list(LAGS))


def lock():
    cfg=setup();tic=monotonic()
    if SUMMARY.exists():assert read(SUMMARY)['spec']==cfg;return
    records=[];stats=defaultdict(Counter);seen=set()
    for meta,r in inventory():
        key=(meta['service'],r['operationId'])
        assert key not in seen;seen.add(key)
        x,why=parse(meta,r);stats[meta['service']][why]+=1
        if x:records.append(x)
    order=sorted(records,key=lambda r:(r['time'],r['ref'],r['service']))
    assert len(seen)==sum(sum(row.values())for row in stats.values())
    publish(SUMMARY,dict(spec=cfg,rows=order,admission=dict(stats),utc=utc(),seconds=monotonic()-tic,
             sheet=table(SUMMARY.with_suffix('.csv'),order)))
    print(utc(),len(order),'of',len(seen),dict(stats))


@lru_cache(1)
def released():
    r=read(SUMMARY);assert r['spec']==setup()and r['sheet']==sha(SUMMARY.with_suffix('.csv'))
    return r['rows']


@lru_cache(1)
def documents():
    rows=released();by_family=defaultdict(list)
    for j,r in enumerate(rows):by_family[r['family']].append(j)
    return {key:(np.array(v,int),np.array([rows[j]['time']for j in v],np.int64))
              for key,v in by_family.items()}


def lookup(ts,now,lag):
    # Per series, only the newest verifiably available observation. Never break a publication tie.
    end=np.searchsorted(ts,now-lag,side='left')
    if end<1 or ts[end-1]+lag<now-FRESHNESS or (end>1 and ts[end-1]==ts[end-2]):return -1,-1
    i=end-1
    if not i or ts[i-1]+lag<now-FRESHNESS or (i>1 and ts[i-1]==ts[i-2]):return i,-1
    assert ts[i-1]<ts[i]<now-lag
    return i,i-1


def inspect_(when,key,lag):
    idx,ts=documents()[key]
    old=np.full(len(when),-1,int);new=old.copy()
    for j,cut in enumerate(when):
        i,k=lookup(ts,cut,lag)
        if i>=0:new[j]=idx[i]
        if k>=0:old[j]=idx[k]
    return new,old


def column(ids):
    data=released()
    fields=np.full((len(ids),2),np.nan)
    for j in np.flatnonzero(ids>=0):
        r=data[ids[j]]
        fields[j]=np.log1p(np.array([r['submitted'],r['accepted']],float)/1.e9)
    return fields


def panel(when,new,old,lag):
    rows=released();current=column(new);origin=column(old)
    control=np.full((len(when),1),np.nan)
    for i in np.flatnonzero(new>=0):
        now=rows[new[i]]['time']+lag
        assert now<when[i]
        if old[i]>=0:assert rows[old[i]]['time']+lag<now
        control[i,0]=(when[i]-now)/DAY
    return {VALUE:current,SHIFT:current-origin,TIME:control}


def profile(t):
    if t not in informative():return [],[]
    z,pre,late,ids,p,y,ends=sequence(t)
    when=np.r_[state(t,EARLY)['times'][pre],z['times'][late]]
    events=[];audit=[]
    for key in sorted(documents()):
        for lag in LAGS:
            today,old=inspect_(when,key,lag)
            where=today[len(pre):]
            n=int((where>=0).sum());unique=len(set(where[where>=0]))
            learn=len(set(today[:len(pre)][today[:len(pre)]>=0]))
            audit.append(dict(task=t,family=key,delay=lag,prior=learn,fit=n,unique=unique))
            if learn<ENOUGH:continue
            for view,values in panel(when,today,old,lag).items():
                good=np.isfinite(values).all(1)
                if good[:len(pre)].sum()<ENOUGH:continue
                effect=np.concatenate([transfer(p,y,values,train,now,True)
                       for train,now in batches(z,pre,late,ends)])
                meta=dict(group=key,view=view,delay=lag,prior=learn,unique=unique)
                events.extend(report(t,z,pre,late,y,meta,good,effect))
    return events,audit


def diagnose():
    tic=monotonic()
    cfg=setup()|dict(archive=sha(SUMMARY),algorithm=sha(Path(value_evidencepower.__file__)),max_age=FRESHNESS,
                   cap=MAXIMUM,penalty=PENALTY,controls=REGULARIZATION,step=UNIT,minimum=ENOUGH)
    if ESTIMATE.exists():assert read(ESTIMATE)['spec']==cfg;return
    rows=[];audit=[]
    for t in TASKS:
        scores,observed=profile(t)
        rows+=scores;audit+=observed
        print(utc(),t,len(scores)//3,round(monotonic()-tic,1),flush=True)
    publish(ESTIMATE,dict(spec=cfg,metrics=table(ESTIMATE.with_suffix('.csv'),rows),
      coverage=table(ROOT/'coverage.csv',audit),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('lock','diagnose'))
    if p.parse_args().step=='lock':lock()
    else:diagnose()

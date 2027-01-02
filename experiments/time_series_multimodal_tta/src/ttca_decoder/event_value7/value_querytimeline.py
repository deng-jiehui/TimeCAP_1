"""Label-free audit of delivery and the open question to which no contract was issued."""
from value_requestfacts import (new,plans,next_planned,bond,read,sha,table,publish,FOLDER,Path,
    ArgumentParser,utc,monotonic,Counter,np,CATALOG)
from value_data import BASE
from value_queryauction import MENU,BOTH
from datetime import datetime,date,timedelta,time
from zoneinfo import ZoneInfo
import value_almanac as jp
import value_vintage as cpi

RECEIPT=FOLDER/'timeline'
US=plans.ZONE
TOKYO=ZoneInfo('Asia/Tokyo')


def timestamp(d,zone,h,m=0):
    return int(datetime.combine(d,time(h,m),tzinfo=zone).timestamp())


def next_open(cut,holidays):
    """A diagnostic clock only, not an official exchange schedule or a redefinition of the target."""
    d=datetime.fromtimestamp(cut,TOKYO).date()
    for j in range(14):
        v=d+timedelta(days=j)
        if v.weekday()>=5 or timestamp(v,TOKYO,9)<=cut:continue
        r=holidays.get((v.year,jp.JAPAN))
        if r is None or r['first']>=cut:return None
        if v.isoformat()in r['dates']:continue
        if (v.month,v.day) in ((12,31),(1,1),(1,2),(1,3)):return None
        return timestamp(v,TOKYO,9)
    return None


def pairs(observations,market):
    """Associate released prints with published same-day, not intraday, changes. Never infer a causal reaction."""
    a={r['date']:r for r in market if 'yield2_change_1'in r['measure']}
    return sorted((max(r['time'],a[r['date']]['ts']),r['date'])for r in observations
             if r['actual']and r['field']=='cpi' and r['date']in a)


def review(cut,end,plans_,holidays,prints,quote,paired):
    p=next_planned(cut,plans_)
    when=timestamp(p[1],US,8,30)if p else None
    opening=next_open(cut,holidays)
    both=bool(when and opening)
    history=[d for tm,d in paired if tm<cut]
    latest=any(r['time']<cut for r in prints)
    if when is not None:assert cut<when
    return dict(plan=int(p is not None),dated_open=int(opening is not None),both=int(both),
       before_open=int(both and when<opening),inside_reference=int(when is not None and when<end),
       past_pair=int(bool(history)),old_quote=int(quote),old_print=int(latest),
       all_known_inputs=int(bool(p and quote and latest)),known_response_to_future=0,
       last_pair=history[-1]if history else '-')


def chronology(t):
    # Metadata only. Neither current labels nor training-period predictions are needed.
    file=BASE/(t+'.npz');assert read(file.with_suffix('.json'))['hash']==sha(file)
    with np.load(file,allow_pickle=False)as a:
        sample=(a['source']!='support')&np.isin(a['stage'],['fit','cal'])
        subset={k:a[k][sample]for k in ['times','end','stage']}
    plans_=plans.bank();holidays=jp.index()
    prints=[r for r in cpi.book()if r['actual']and r['field']=='cpi']
    paired=pairs(prints,[v for v in bond.records('retrospective')if v['code']==bond.CODES[0]])
    series=new(t)
    j,=np.flatnonzero((series['key']=='rates_US Treasury')&
                     (series['field']=='two year yield change over 1 published intervals'))
    rows=[]
    for i,clock in enumerate(subset['times']):
        ix,=np.flatnonzero(series['time']==clock)
        ok=np.isfinite(series['x'][ix,j])
        if ok:assert 0<series['when'][ix,j]<clock
        record=review(int(clock),int(subset['end'][i]),plans_,holidays,prints,ok,paired)
        rows.append(dict(task=t,part=str(subset['stage'][i]),cut=int(clock),**record))
    return rows


def trace(t,rec,inputs):
    folder=FOLDER/'reservations'/'cal'
    meta=read(FOLDER/'continuation'/(t+'.json'))['catalog']
    with np.load(folder/(t+'.npz'),allow_pickle=False)as a:counter=Counter(a[BOTH].tolist())
    rows=[]
    for key,slots in rec['origin'].items():
        k=int(key);v=meta['actions'][k];name=meta['fields'][v['measure']]
        if not counter[k]:continue
        answers=[next(u for u in inputs if u['t']==t and u['slot']==s and u['arm']==BOTH)for s in slots]
        assert all(u['intended']==k and u['informed_success']for u in answers)
        rows.append(dict(task=t,id=k,requests=counter[k],slots=','.join(map(str,slots)),
             initial=any(u['valid']for u in answers),issuer=name['source'],measure=name['metric'],
             topics=' | '.join(u['topic']for u in answers),terms=' | '.join(u['terms']for u in answers)))
    assert sum(v['requests']for v in rows)==sum(n for k,n in counter.items()if k>=0)
    return rows


def summary(rows):
    keys=[k for k in rows[0]if k not in ('task','cut','part','last_pair')]
    return dict(n=len(rows),unique_pairs=len({r['last_pair']for r in rows}-{'-'}),
         **{k:sum(r[k]for r in rows)for k in keys})


def main():
    ArgumentParser(description=__doc__).parse_args()
    start=monotonic();p=FOLDER/'instructions'/'grounded.json'
    roles=read(p)['rows']
    task,=[u['t']for u in roles if u['arm']==BOTH and u['decision']=='discover'
         and u['terms']=='US CPI two year yield Nikkei inverse correlation']
    usage=[x for t,rec in read(MENU)['records'].items()if rec['origin']for x in trace(t,rec,roles)]
    cfg=dict(code=sha(Path(__file__)),items=sha(p),assigned=sha(MENU),store=sha(CATALOG),
        dates=sha(plans.MANIFEST),japan=sha(jp.STAMP),vintages=sha(cpi.REPORT),
        counts=sum(x['requests']for x in usage),actions=len(usage))
    marker=RECEIPT/'complete.json'
    if not marker.exists():
        rows=chronology(task)
        stats={s:summary([r for r in rows if r['part']==s])for s in ['fit','cal']}
        stats['pooled']=summary(rows)
        publish(marker,dict(cfg=cfg,stats=stats,files={k:table(RECEIPT/(k+'.csv'),v)for k,v in
            [('assignments',usage),('dates',rows)]},seconds=monotonic()-start,utc=utc()))
    v=read(marker)
    assert cfg==v['cfg']
    for k,w in v['files'].items():assert sha(RECEIPT/(k+'.csv'))==w
    print(cfg['actions'],cfg['counts'],v['stats'])


if __name__=='__main__':main()

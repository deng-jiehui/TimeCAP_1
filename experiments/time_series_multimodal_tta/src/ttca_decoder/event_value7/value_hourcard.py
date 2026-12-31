"""Aligned issue-pairs as small searchable summaries. The same valid hours appear on both sides."""
from value_bulletin import (GROUPS,ISSUES,TASKS,CYCLES,OUT,SETUP,data,sha,Path,
                    manifest,read_for,locations,horizon,NUMERIC,H,HISTORY,VALID,DAY,read,np,utc,
                    monotonic,save_npz,publish,digest,Counter,lru_cache)
from value_mosaic import REGIONS
from datetime import datetime,timezone
import warnings
import value_bulletin

ROOT=ISSUES/'cards'
LABELS={'PPO':'precipitation chance %','P06':'6 h precip accumulation chance %','PCO':'precipitation occurrence',
       'TMP':'temperature F','DPT':'dewpoint F','WSP':'wind speed','POZ':'freezing precipitation %',
       'POS':'snow %','TYP':'rain type listed','CIG':'ceiling category','VIS':'visibility category'}
STRONG=('PPO','P06','PCO','TYP')
DISPLAY=('PPO','PCO','P06','TYP','POS','POZ','TMP','DPT','WSP','CIG','VIS')
AGENCY='National Weather Service GFS LAMP station guidance'
NEAR='station guidance'
NEIGHBOR='regional station guidance'
FULL='whole day station guidance'
FAR='whole day regional guidance'
CHANNELS=(NEAR,NEIGHBOR,FULL,FAR)
MODES=('labels','clock')


def measure(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmean(x,axis=axis),np.nanmax(x,axis=axis)


def stats(views):
    d={}
    for name in DISPLAY:
        x=np.stack([v[name]for v in views])
        both=measure(x,None)
        for k,s in zip(('mean','peak'),both):d[LABELS[name]+' '+k]=s
    return d


def render(region,group,cut,start,hours,version):
    """One human-readable bulletin. No report-derived rank or label inserted."""
    names=[s for s,_,_ in group]
    city=REGIONS[region]
    issue=group[0][1]['time']
    assert all(d['time']==issue and d['when']<cut for _,d,_ in group)
    def fmt(k):return datetime.fromtimestamp(int(k),timezone.utc).strftime('%Y-%m-%d %H:%M')
    title=city+' hourly airfield forecast at '+', '.join(names)
    text=[AGENCY+', issued '+fmt(issue)+' UTC. Hourly slots start '+fmt(start)+' UTC for '+str(hours)+' hours.']
    if len(names)>1:text.append('Station means within each slot, ignoring unavailable values.')
    for k in DISPLAY:
        u=measure(np.stack([v[k] for _,_,v in group]))[0]
        if not np.isfinite(u).any():continue
        line=LABELS[k]+': '+' '.join(str(int(round(x)))if np.isfinite(x)else '-'for x in u)
        text.append(line)
    message='\n'.join(text)
    assert len(message)<=1500 and version in (0,1)
    return title,message


def empty():
    fields={k:np.empty(0)for k in DISPLAY}
    return {k:np.nan for k in (LABELS[field]+' '+w for field in fields for w in ('mean','peak'))}


def packet(region,sites,cut,start,width):
    assert cut<=start and width in (HISTORY,VALID)
    current,previous=CYCLES
    details=[]
    for s in sites:
        doc=read_for(s,int(cut),current)
        old=read_for(s,int(cut),previous)if width==HISTORY else None
        if doc is None or (width==HISTORY and old is None):continue
        if old:assert old['when']<doc['when']<cut
        views=[horizon(d,start,width)if d else None for d in (old,doc)]
        if not all(np.isfinite(v['PPO']).all()for v in views if v):continue
        assert all(d is None or (start>=d['time']+H and start+(width-1)*H<=d['time']+25*H)
                   for d in (old,doc))
        details.append((s,(old,doc),views))
    samples=[];names=list(empty())
    for j in (0,1):
        items=[(s,d[j],views[j])for s,d,views in details if d[j]]
        if not items:
            samples.append(dict(x=list(empty().values()),clock=0,text='',title='',trace=''))
            continue
        packet_=stats([v for _,_,v in items])
        assert list(packet_)==names
        head,body=render(region,items,cut,start,width,j)
        samples.append(dict(x=list(packet_.values()),clock=items[0][1]['when'],title=head,text=body,
                  trace=digest([(s,d['url'],d['signature'])for s,d,v in items])))
    return samples,names


def flag():return ROOT/'complete.json'


def spec():
    return dict(reader=sha(Path(__file__)),parser=sha(Path(value_bulletin.__file__)),input=sha(SETUP),
         archive=[sha(manifest(h))for h in CYCLES],rules=dict(minutes=90,pair=HISTORY,extended=VALID),
         admitted='only issue times plus 90 minutes strictly less than cutoff')


def materialize():
    dest=flag()
    cfg=spec()
    start=monotonic()
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    keys={}
    for t in TASKS:
        zone=set(locations(t))&set(GROUPS)
        if not zone:continue
        region,=zone
        z=data(t)
        records={(q,m):[]for q in CHANNELS for m in MODES}
        for ix,cut in enumerate(z['times']):
            prior={}
            for q in CHANNELS:
                sites=GROUPS[region][:1] if q in (NEAR,FULL)else GROUPS[region]
                width=HISTORY if q in (NEAR,NEIGHBOR)else VALID
                for m in MODES:
                    valid_at=int(z['start'][ix]) if m=='labels'else int(cut)
                    k=(sites,valid_at,width)
                    if k not in prior:
                        if z['source'][ix]=='support':
                            prior[k]=[dict(x=list(empty().values()),clock=0,text='',title='',trace='')]*2,list(empty())
                        else:prior[k]=packet(region,sites,int(cut),valid_at,width)
                    pair,terms=prior[k]
                    records[q,m].append(pair)
        keys[t]={}
        for (q,m),rows in records.items():
            arrays={label:np.array([[r[j][key] for j in (0,1)]for r in rows])for key,label in
                 (('x','values'),('clock','times'),('title','titles'),('text','body'),('trace','traces'))}
            stamp=arrays['times']
            observed=stamp[:,1]>0
            assert (stamp<z['times'][:,None]).all()
            if m=='labels':assert (z['start'][observed]==z['times'][observed]).all()
            if q in (NEAR,NEIGHBOR):assert ((stamp[:,0]>0)==observed).all()
            key=m+'/'+q
            path=dest.parent/t/(digest(key)[:12]+'.npz')
            key_hash=save_npz(path,**arrays,terms=terms,ids=z['ids'])
            keys[t][key]=dict(file=path.name,signature=key_hash,available=int(observed.sum()))
        print(utc(),t,{k:v['available']for k,v in keys[t].items()},round(monotonic()-start,2),flush=True)
    publish(dest,dict(spec=cfg,tasks=keys,utc=utc(),seconds=monotonic()-start))


@lru_cache(60)
def fetch(t,key,mode='labels'):
    assert key in CHANNELS and mode in MODES
    meta=read(flag())
    assert meta['spec']==spec()
    if t not in meta['tasks']:return None
    config=meta['tasks'][t][mode+'/'+key]
    f=flag().parent/t/config['file']
    assert sha(f)==config['signature']
    with np.load(f,allow_pickle=False)as z:out=dict(z)
    np.testing.assert_array_equal(data(t)['ids'],out['ids'])
    return out


if __name__=='__main__':materialize()

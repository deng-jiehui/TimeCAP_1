"""Learn which time in a visible bulletin can explain a prior forecast error, using the same fit for all domains."""
from value_sequences import (AREA,VIEW,SEED,OUT,Path,read,sha,publish,table,digest,np,Counter,defaultdict,
                monotonic,utc,ArgumentParser,lru_cache,parse,signature,strips,TASKS)
from value_consistency import (state,joint,previous,raw,training,subject,STAGES,MIN,REG,SIMULATIONS,
                periods,part,strength,contract,innovation,EPS,SPEC)
from value_repeatable import lead
from value_unite import ALL
import value_consistency,value_sequences
import warnings

BASIS=('all','opening half','closing half','first quarter','middle left','middle right','last quarter')
DESCRIPTION=('level','change','high','low')


def group(d):return d['channel']+' | '+d['issuer']


def summary(block):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        v=np.nanmean(block,axis=-1)
        return np.where(np.isfinite(block).sum(-1)*2>=block.shape[-1],v,np.nan)


def summarize(x):
    """A common multiscale dictionary. Data are always printed oldest to newest. No interpolation."""
    n=x.shape[-1]
    assert n>=3
    a,b=np.array_split(x,2,axis=-1)
    earlier,later=summary(a),summary(b)
    out={'level':summary(x),'change':later-earlier}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        sufficient=np.isfinite(out['level'])
        out['high']=np.where(sufficient,np.nanmax(x,-1),np.nan)
        out['low']=np.where(sufficient,np.nanmin(x,-1),np.nan)
    out[BASIS[1]]=earlier
    out[BASIS[2]]=later
    if n>=8:
        for tag,a in zip(BASIS[3:],np.array_split(x,4,axis=-1),strict=True):
            out[tag]=summary(a)
    return out


@lru_cache(27000)
def features(key):
    d=strips()[0][key]
    assert d['content']==signature(d['body'])
    data=parse(d['body'])
    matrix=np.asarray(list(data.values()))
    vals=summarize(matrix)
    return {name+' / '+when:float(row[j])for when,row in vals.items()
                 for j,name in enumerate(data)if np.isfinite(row[j])}


def base(t,stage,permuted=False):
    end=joint(t,stage)[0]['times'].min()
    arrays=defaultdict(list)
    for phase in previous(stage):
        z=joint(t,phase)[0]
        use=z['end']<end
        idx=z['ix'][use]
        obs=dict(ids=z['ids'][use],ix=idx,times=z['times'][use],end=z['end'][use],x=state(z)[use],
                 p=z['p'][:,use].mean(0),y=training(t)[idx],lead=lead(z)[use])
        for k,d in obs.items():arrays[k].append(d)
    h={k:np.concatenate(v)for k,v in arrays.items()}
    assert np.all(np.diff(h['ix'])>0)and max(h['end'])<end
    if permuted:h['y']=np.random.default_rng(SEED).permutation(h['y'])
    return h,end


def observed(h):
    docs,available=strips()
    total=defaultdict(list)
    for i,uid in enumerate(h['ids']):
        done=set()
        for key in available.get(uid,[]):
            d=docs[key]
            assert d['ts']<h['times'][i]
            title=d['title']
            topic=(group(d),title)
            assert topic not in done
            total[topic].append((i,key))
            done.add(topic)
    return total


def forms(h,records):
    # Match origin-to-target delay in the law. A different lead is a different prediction question.
    at=np.array([i for i,key in records])
    for lag in np.unique(h['lead'][at,0]):
        i=at[h['lead'][at,0]==lag]
        if len(i)<MIN:continue
        idx=set(i.tolist())
        keys=[k for j,k in records if j in idx]
        yield float(lag),i,keys


def packs(h,g,ix,refs,masks):
    x=[features(k)for k in refs]
    terms=sorted(set.union(*(set(u)for u in x)))
    if not terms:return
    values=np.array([[d.get(k,np.nan)for k in terms]for d in x])
    valid=np.isfinite(values)
    sufficient=(valid.sum(0)>=MIN)
    for m in masks:sufficient&=valid[m[ix]].sum(0)>=MIN//2
    counts=defaultdict(list)
    for j in np.flatnonzero(sufficient):counts[valid[:,j].tobytes()].append(j)
    for entry in counts.values():
        ok=valid[:,entry[0]]
        yield dict(group=g,x=values[ok][:,entry],i=ix[ok],keys=np.array(terms)[entry],
                   refs=[k for k,f in zip(refs,ok)if f])


def inspect(h,g,ix,refs):
    # The cut is relative to the first time this layout and horizon were available.
    stamps=h['times'][ix]
    cuts=periods(stamps,h['end'][ix],True)
    masks=[]
    for v in cuts:
        mask=np.zeros(len(h['times']),bool);mask[ix]=v
        masks.append(mask)
    if not masks[0].any()or not masks[1].any():return
    assert h['end'][masks[0]].max()<h['times'][masks[1]].min()
    winners={};none=np.zeros(SIMULATIONS);count=0
    for pack in packs(h,g,ix,refs,masks):
        score,recurring=strength(h,pack,masks)
        count+=len(pack['keys'])
        none=np.maximum(none,recurring[:,1:].max((0,2)))
        for j,key in enumerate(pack['keys']):
            name,window=key.rsplit(' / ',1)
            k=int(recurring[j,0].argmax())
            value=recurring[j,0,k]
            if value<=winners.get(name,{}).get('support',0.):continue
            best=contract(h,pack,j,k,score,value)
            if best['slope']!=0.:
                winners[name]=dict(best,field=name,window=window)
    strongest=sorted(winners.values(),key=lambda r:-r['support'])
    return count,none,strongest


def fit(t,s,shuffle=False):
    h,cut=base(t,s,shuffle)
    samples=observed(h);cases=[];nulls=[]
    for (g,title),rows in sorted(samples.items()):
        if len(rows)<MIN:continue
        for lag,ix,keys in forms(h,rows):
            n,b,contenders=inspect(h,g,ix,keys)
            if not contenders:continue
            nulls.append(b)
            cases.append(dict(task=t,group=g,title=title,lead=lag,count=len(ix),codes=n,
                    from_time=int(h['times'][ix].min()),last=int(h['end'][ix].max()),rules=contenders))
    if cases:
        control=np.maximum.reduce(nulls)
        for c,b in zip(cases,nulls):
            for r in c['rules']:
                for tag,vec in [('global',control),('local',b)]:
                    power=r['support']**2
                    r[tag]=float(max(0.,1.-np.mean(vec**2)/power))
                    r[tag+'_tail']=float((1+(vec>=r['support']).sum())/(len(vec)+1))
    return dict(task=t,cut=int(cut),until=int(h['end'].max()),origins=len(h['ids']),subjects=cases)


def stamp(s):return AREA/s/'discovery.json'


def config(s):
    return dict(seed=SEED,program=sha(Path(__file__)),content=sha(VIEW),
        terms=list(DESCRIPTION+BASIS),minimum=MIN,rule=sha(Path(value_consistency.__file__)),
        parent=[sha(raw(q))for q in (*previous(s),s)],creator=sha(Path(value_sequences.__file__)))


def discover(s):
    now=monotonic()
    req=config(s);path=stamp(s)
    if path.exists():
        assert read(path)['spec']==req
        return
    assert not (OUT/'frozen.json').exists()
    scores={};rows=[]
    for label,shuffled in [('settled',False),('permuted',True)]:
        scores[label]={}
        for t in TASKS:
            result=fit(t,s,shuffled)
            scores[label][t]=result
            if shuffled:continue
            for item in result['subjects']:
                r=item['rules'][0]
                rows.append(dict(**{k:v for k,v in item.items()if k!='rules'},
                   **{k:r[k]for k in ('key','outcome','slope','support','global','global_tail','local','local_tail')}))
            print(utc(),s,t,len(result['subjects']),sum(x['rules'][0]['global']>0. for x in result['subjects']),
                  round(monotonic()-now,1))
    audit=table(path.parent/'subjects.csv',rows)
    publish(path,dict(spec=req,scores=scores,identity=digest(scores),subjects=audit,
               utc=utc(),seconds=monotonic()-now))


@lru_cache(3)
def scores(s):
    x=read(stamp(s))
    assert x['spec']==config(s)and x['identity']==digest(x['scores'])
    return x['scores']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    for s in p.parse_args().stages:discover(s)

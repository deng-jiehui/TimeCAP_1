"""Union of frozen evidence sets. Each alternative has a clock, an issuer, and a bill.

No model-specific shortlist, no future frequency screen, and no outcomes in the catalogue.
Prices count as a returned issue, not an assertion that their individual raw rows are free.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap

from value_probes import forecasts,columns as include,name as probe,metrics,brier
from value_exposures import AREA,MARK as EXPOSE,load as reports
import value_exposures,value_probes
from scipy.special import expit,logit,softmax,ndtri
from scipy.stats import rankdata
from hashlib import sha256
from value_transit import DONE as CARDS,load as issued
from value_tickets import COMPLETED,LEXICON,FEEDS,REGULAR
from value_channels import GUIDANCE,WEATHER,PUBLIC,QUOTE
from value_exposures import OLD,FIXED_EQUIVALENT
from value_entrant import STAMP
import value_transit,value_tickets,value_lexicon

HOUSE=ROOT/'sets'
BOOK=HOUSE/'atlas.json'
POWER=24
LANG='article'
DEPTH=('fit','cal','review')
HARMONIC='market displacement'
ISSUE='terminal terms'
PRESS='publisher words'


def document(topic,code,title,axis,fields,x,at,receipt,origin,expense=1,display=None):
    assert len(x)==len(at)==len(receipt)
    assert x.shape[1]==len(fields)and not np.isinf(x).any()
    assert not np.any(np.isfinite(x[at<=0]))
    return dict(topic=topic,issuer=code,title=title,axis=axis,terms=list(fields),
                expense=int(expense),display=list(display if display is not None else fields),
                origin=origin,x=x,at=at,receipt=receipt)


def dispatches(t):
    for j,r in enumerate(issued(t)):
        if r['related']:continue
        # Price windows are taken from the same two named prints for all instruments below.
        if r['origin']=='quotes'or r['origin'].startswith('body:'):continue
        if ' + 'in r['code']:continue
        yield document(r['group'],r['code'],r['title'],r['axis'],r['keys'],r['x'],r['time'],
               r['receipt'],'cards/'+str(j),r['cost'],r['fields'])


def bulletin(t):
    for j,r in enumerate(library(t)):
        if r['kind']!=ARTICLE:continue
        yield document(PRESS,r['code'],r['title'],r['service'],r['tokens'],r['normal'],r['clock'],
                       r['links'],'article/'+str(j))


def archive(t):
    u=data(t);r=reports(t)
    for i,(typ,g,issuer,name)in enumerate(r['records']):
        if typ==FIXED_EQUIVALENT or g in (*OLD,GUIDANCE,WEATHER,PUBLIC,QUOTE):continue
        at=r['time'][:,i];keep=(at>0)&(at<u['times'])
        tags=r['group']==i
        x=np.where(keep[:,None],r['matrix'][:,tags],np.nan)
        terms=r['names'][tags]
        expense=1+int(any('difference' in a or 'change'in a for a in terms))
        # Fingerprint the exact as-issued view, including the actual missing-field mask.
        def fingerprint(j):
            if not keep[j]:return ''
            return digest([str(issuer),int(at[j]),sha256(x[j].tobytes()).hexdigest()])
        ids=np.array([fingerprint(j)for j in range(len(keep))])
        yield document(str(typ),str(issuer),str(name),str(g),list(terms),x,np.where(keep,at,0),ids,
                        'releases/'+str(i),expense)


def dedicated(t):
    meta,raw=tickets(t)
    for r in meta:
        if r['focus']:continue
        j=str(r['receipt']);issue=raw[j+'_sent'];ref=raw[j+'_refs'];x=raw[j+'_extent']
        if r['kind']=='market':
            assert r['name']not in REGULAR
            value=x[:,0]-x[:,1]
            yield document(HARMONIC,r['name'],r['topic'],str(r['anchor'])+' minutes',
                  ['signed magnitude percentile','absolute magnitude percentile'],
                  np.column_stack([value,abs(value)]),issue,ref,'price/'+j,2)
        else:
            assert r['kind']=='terminal'
            w=raw[j+'_trigger'];keys=r['tags']
            vals=np.column_stack([w,x])
            labels=[name+' '+flag for name in ('any','extent')for flag in keys]
            yield document(ISSUE,r['name'],r['topic'],'first 24 hours after arrival',labels,
                       vals,issue,ref,'terminal/'+j)


def organize(t):
    u=data(t);h,z=history(t,'fit')
    ix=h['ix'];xs=[];times=[];links=[];items=[];group=[]
    assert np.max(u['end'][ix])<np.min(z['times'])
    for supplier in (dispatches,bulletin,archive,dedicated):
        for d in supplier(t):
            raw=d.pop('x');st=d.pop('at');keys=d.pop('receipt')
            assert d['expense']>0
            valid=(st>0)&np.isfinite(raw).any(1)&(u['source']!='support')
            if valid[ix].sum()<POWER:continue
            assert np.all(st[valid]<u['times'][valid])and np.all(keys[valid]!='')
            if not np.all(st[valid]>0):raise ValueError(d)
            x=np.where(valid[:,None],raw,np.nan)
            assert len(d['terms'])==len(d['display'])
            group.extend([len(items)]*raw.shape[1]);items.append(d)
            xs.append(x);times.append(np.where(valid,st,0));links.append(np.where(valid,keys,''))
    a=np.column_stack(times)
    out=dict(ids=u['ids'],at=a,receipt=np.column_stack(links),x=np.column_stack(xs),group=np.asarray(group))
    assert len(set(d['origin']for d in items))==len(items)
    return items,out,digest(h['ids'].tolist())


def settings():
    return dict(software=sha(Path(__file__)),source=sha(SETUP),inputs=[sha(m)for m in
                (CARDS,COMPLETED,EXPOSE,LEXICON,FEEDS,STAMP)],seed=SEED,seeds=list(SEEDS),coverage=POWER,
                helpers=[sha(Path(m.__file__))for m in (value_transit,value_exposures,value_tickets,value_lexicon)])


def build():
    start=monotonic();f=BOOK;cfg=settings()
    if f.exists():
        for t in TASKS:bank(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};rows=[]
    for t in TASKS:
        note=HOUSE/'bank'/(t+'.json');p=note.with_suffix('.npz')
        if not note.exists():
            tick=monotonic();items,d,train=organize(t)
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k in d:np.testing.assert_equal(src[k],d[k])
            publish(note,dict(cfg=cfg,fingerprint=sha(p),items=items,support=train,
                   seconds=monotonic()-tick,utc=utc()))
        r=read(note);assert r['cfg']==cfg and sha(p)==r['fingerprint']
        files[t]=sha(note)
        for j,rec in enumerate(r['items']):
            rows.append(dict(task=t,index=j,dimensions=len(rec['terms']),**{k:v for k,v in rec.items()
                  if k not in ('terms','display')}))
        print(t,len(r['items']),Counter(k['topic']for k in r['items']),round(monotonic()-start,1))
    publish(f,dict(cfg=cfg,files=files,index=table(f.with_suffix('.csv'),rows),seconds=monotonic()-start,utc=utc()))


@lru_cache(7)
def bank(t):
    root=read(BOOK);f=HOUSE/'bank'/(t+'.json');n=read(f);p=f.with_suffix('.npz')
    assert n['cfg']==root['cfg']==settings()and root['files'][t]==sha(f)and n['fingerprint']==sha(p)
    with np.load(p,allow_pickle=False)as src:pack=dict(src)
    np.testing.assert_array_equal(pack['ids'],data(t)['ids'])
    return n['items'],pack


if __name__=='__main__':ArgumentParser().parse_args();build()

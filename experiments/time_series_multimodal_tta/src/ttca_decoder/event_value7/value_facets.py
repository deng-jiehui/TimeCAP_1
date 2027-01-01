"""Read the broad claim and the explicitly named categories in the *same* issued record.

No outcome definitions in the adapters. A weight describes the strength of a reference
to a term; a zero in a returned document denotes absence of the term, not physical absence.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_vintages import archive as cycles,locations,MARK as PFM,table as legend
from value_brief import LABELS,taf_token
from value_tickets import AIR,stations,fields,BULLETINS,COMPLETED,LEXICON
from value_almanac import STAMP as ALMANAC,shelf as plans,response as includes,SERVICE
import value_vintages,value_brief,value_broadcast,value_almanac
from datetime import datetime,timezone

ROOM=ROOT/'conditions'
NOTE=ROOM/'collections.json'
POINT='point bulletin'
AERO='airport forecast'
TAPE='trading interval'
PAPER='written announcement'
DATES='published calendar'
OTHERS='release'
POINTS=tuple(legend.LIQUID+legend.FROZEN)
NAMES={w:LABELS.get(w,w.lower())for w in POINTS}
SPAN=24*3600
HALF=SPAN//2
LENS=('current','target')
EXTRA='reported nonzero snow accumulation'
TRACE='trace snow accumulation'
SAMPLE=24
LIMITED=32
MONEY='magnitude'
AGE=86400


def snowfall(word):
    if word=='T':return TRACE
    if re.fullmatch(r'\d{1,2}(?:-\d{1,2})?',word):
        if max(int(n)for n in word.split('-'))>0:return EXTRA
    return ''


def additions(doc):
    # Recover omitted rows from the original right-justified columns, only up to the second date axis.
    text=doc['body'].splitlines()
    sent=datetime.fromtimestamp(doc['issued'],timezone.utc).replace(tzinfo=None)
    clock,_=legend.axes(text,sent)
    for line in text:
        if line[:13].strip()!='SNOW 12HR':continue
        for hit in re.finditer(r'\S+',line[13:]):
            j=hit.end()//3-1
            if hit.end()%3 or not 0<=j<len(clock):continue
            item=snowfall(hit.group())
            if item:yield int(clock[j].replace(tzinfo=timezone.utc).timestamp()),item


def point(doc,start):
    end=start+SPAN;peak={};totals=[];probs=[];coverage=0
    count=Counter()
    for s in doc['spans']:
        time=s['end'];name=s['field'];token=s['token']
        if name in ('POP 12HR','QPF 12HR'):
            if start<=time-HALF and time<=end:
                x=legend.number(token)
                if not np.isfinite(x)or x<0:continue
                if name=='POP 12HR'and x<=100:probs.append(x/100.)
                elif name=='QPF 12HR'and x<=25:totals.append(x)
        elif start<=time<end:
            if name=='TEMP':coverage+=1
            if name in POINTS and token in legend.RAIN:
                tag=NAMES[name]
                peak[tag]=max(peak.get(tag,0.),legend.RAIN[token]/4.)
                count[tag]+=1
    for time,item in additions(doc):
        if start<=time-HALF and time<=end:
            peak[item]=1.;count[item]+=1
    if coverage<4:return None
    return dict(peak=peak,length={w:min(v/8.,1.)for w,v in count.items()},gain=max(probs,default=np.nan),
               value=sum(totals)if totals else np.nan)


def terminal(doc,start):
    peak={};duration=defaultdict(int);seen=False
    for g in doc['groups']:
        a=max(start,g['a']);b=min(start+SPAN,g['b'])
        if b<=a:continue
        seen=True
        for word,definition in fields(g['body']):
            tag=definition+' ('+word+')'
            peak[tag]=1.
            # Intersecting temporary periods can overlap. This is the longest stated span.
            duration[tag]=max(duration[tag],b-a)
    if not seen:return None
    return dict(peak=peak,length={w:v/SPAN for w,v in duration.items()},
                  gain=max(peak.values(),default=0.),value=max(duration.values(),default=0)/SPAN)


def forecast(u,which,issuer,docs,view,ix,words):
    records={};include=Counter()
    for mode in LENS:
        out=[]
        for i,doc in enumerate(docs):
            if not doc or u['source'][i]=='support':
                out.append(None);continue
            assert 0<doc['ts']<u['times'][i]
            at=u['times'if mode=='current'else'start'][i]
            out.append(view(doc,int(at)))
        records[mode]=out
        if mode==LENS[0]:
            include=Counter(k for i in ix if out[i]for k in out[i]['peak'])
    vocab=words or list(sorted(include))
    if not vocab:return
    cols={}
    for mode,r in records.items():
        for name in ('peak','length'):
            cols[mode+'_'+name]=np.array([[o[name].get(k,0.)for k in vocab]if o else [np.nan]*len(vocab)for o in r])
        for name in ('gain','value'):
            cols[mode+'_'+name]=np.asarray([o[name]if o else np.nan for o in r])
    ts=np.array([d['ts']if d else 0 for d in docs])
    sha_=np.array([d['uid'if which==POINT else'sha']if d else ''for d in docs])
    return dict(kind=which,issuer=issuer,vocab=vocab,cost=1),dict(at=ts,refs=sha_,**cols)


def bulletins(t,u,ix):
    db=cycles()
    for region in sorted(locations(t)):
        if region not in db['lookup']:continue
        docs=[]
        for tm in u['times']:
            idx=db['lookup'][region].get(str(tm))
            docs.append(db['documents'][idx[1]]if idx and idx[1]else None)
        fields_=list(dict.fromkeys([*NAMES.values(),EXTRA,TRACE]))
        yield forecast(u,POINT,region,docs,point,ix,fields_)
    for port in AIR.get(t,()):
        yield forecast(u,AERO,port,stations(port),terminal,ix,[])


def same(x,at,receipt,w=None,s=None):
    return dict(at=at,refs=receipt,**{f'{mode}_{name}':arr for mode in LENS
        for name,arr in (('peak',x),('length',x),('gain',np.nanmax(np.where(np.isfinite(x),x,0.),axis=1)
           if s is None else s),('value',w if w is not None else np.full(len(at),np.nan)))})


def notices(t,u,ix):
    # A dated calendar groups public announcements but charges one lookup per issuer topic.
    issued=np.zeros((len(u['ids']),len(SERVICE)),np.int64);x=np.full(issued.shape,np.nan)
    links=[[]for _ in issued]
    for i in np.flatnonzero(u['source']!='support'):
        for label,row in plans(u,i).items():
            j=SERVICE.index(label);issued[i,j]=row['first']
            x[i,j]=includes(u,i,row)
            links[i].append(row['sha'])
    keep=np.isfinite(x[ix]).sum(0)>=SAMPLE
    if np.any(keep):
        z=x[:,keep]
        names=[s for j,s in enumerate(SERVICE)if keep[j]]
        yield dict(kind=DATES,issuer='official dates',vocab=names,cost=len(names)),same(z,issued.max(1),
                     np.array([digest(k)if k else ''for k in links]))
    for row in library(t):
        if row['kind']!=ARTICLE:continue
        y=row['normal']
        active=np.argsort(-np.nansum(y[ix],axis=0),kind='stable')[:LIMITED]
        words=[row['tokens'][j]for j in active]
        yield dict(kind=PAPER,issuer=row['title'],vocab=words,cost=1),same(y[:,active],row['clock'],row['links'])


def prices(t,u,ix):
    meta,cols=tickets(t)
    grouped=defaultdict(list)
    for r in meta:
        if r['focus']==0 and r['kind']=='market':grouped[r['anchor']].append(r)
    for anchor,rows in grouped.items():
        columns=[];names=[];signals=[];links=[]
        for r in rows:
            j=str(r['receipt']);columns.append(cols[j+'_extent'])
            names.extend([r['name']+' '+k for k in r['tags']]);signals.append(cols[j+'_sent']);links.append(cols[j+'_refs'])
        codes=np.column_stack(columns)
        at=np.column_stack(signals).max(1)
        refs=np.asarray([digest(v.tolist())if st else ''for v,st in zip(np.column_stack(links),at,strict=True)])
        yield dict(kind=TAPE,issuer=str(anchor)+' minutes before cutoff',vocab=names,cost=2*len(rows)),same(codes,at,refs)


def make(t):
    u=data(t);h,_=history(t,'fit')
    meta=[];pack=dict(ids=u['ids'])
    for source in (bulletins,notices,prices):
        for result_ in source(t,u,h['ix']):
            if result_ is None:continue
            r,x=result_;clock=x['at'];live=clock>0
            if live[h['ix']].sum()<SAMPLE:continue
            assert np.all(clock[live]<u['times'][live])
            assert np.all((x['refs']!='')==live)
            assert len(r['vocab'])==len(set(r['vocab']))
            for k,v in x.items():
                if k not in ('at','refs'):
                    assert len(v)==len(clock)
                    v=np.where(live.reshape((-1,)+(1,)*(v.ndim-1)),v,np.nan)
                pack[str(len(meta))+'_'+k]=v
            meta.append(r)
    return meta,pack


def settings():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),first=sha(SETUP),sample=SAMPLE,
      window=SPAN,book=sha(LEXICON),calendar=sha(ALMANAC),terms=sha(BULLETINS),editions=sha(PFM),quotes=sha(COMPLETED),
      source=[sha(Path(m.__file__))for m in (value_vintages,value_brief,value_broadcast,value_almanac)])


def build():
    tic=monotonic();cfg=settings()
    if NOTE.exists():
        for t in TASKS:collection(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};columns=[]
    for t in TASKS:
        f=ROOM/'raw'/(t+'.json');p=f.with_suffix('.npz')
        if not f.exists():
            at=monotonic();meta,pack=make(t)
            if not p.exists():save_npz(p,**pack)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in pack.items():np.testing.assert_equal(src[k],v)
            publish(f,dict(cfg=cfg,fields=meta,hash=sha(p),seconds=monotonic()-at,utc=utc()))
        d=read(f);assert d['cfg']==cfg and d['hash']==sha(p)
        files[t]=sha(f)
        for j,r in enumerate(d['fields']):columns.append(dict(task=t,j=j,group=r['kind'],issuer=r['issuer'],
                                                     cost=r['cost'],terms=len(r['vocab'])))
        print(t,len(d['fields']),round(monotonic()-tic,1))
    publish(NOTE,dict(cfg=cfg,files=files,table=table(NOTE.with_suffix('.csv'),columns),
             utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def collection(t):
    f=ROOM/'raw'/(t+'.json');r=read(f);p=f.with_suffix('.npz')
    m=read(NOTE);assert r['cfg']==m['cfg']==settings()and r['hash']==sha(p)and sha(f)==m['files'][t]
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(data(t)['ids'],d['ids'])
    pack=[]
    for j,info in enumerate(r['fields']):
        fields_={k.split('_',1)[1]:v for k,v in d.items()if k.startswith(str(j)+'_')}
        pack.append(info|fields_)
    return pack


if __name__=='__main__':ArgumentParser().parse_args();build()

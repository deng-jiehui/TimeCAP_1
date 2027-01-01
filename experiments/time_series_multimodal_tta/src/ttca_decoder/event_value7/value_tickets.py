"""Executable searches for time-specific events. No action can borrow a different measurement.

Reuse search strings. A card is a bounded sequence of short direct statements with a source and
a single accessibility time. Only ex-ante metadata is visible to the chooser.
"""
from value_expansion import (IDEAS,ROOT,STAMP,informative,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,
       ArgumentParser,monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,
       save_npz,fixed,SPEC,training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,
       moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,
       STATION,ARTICLE,VIEW,MIN,periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,
       re,legacy,write,request,REVISION,SYSTEM,LIMIT,verify,CONNECTIONS,SERVICE,ALMANAC,shelf,response,schedule,
       MARKET,REGULAR,aligned,NAMES,VERSIONS,proposals,symbols,reports)
from value_antecedent import groups,feedback,examples,series
from value_expansion import facts,short
import value_expansion,value_antecedent
from value_supplier import NOTE as FEEDS,additional,path as stamped,original
from value_laboratory import key,raw_,DEST,DRAWS,CAPS,codes,LENSES,entries
from value_ledgerday import TRIAL as CALENDAR
from value_broadcast import NOTE as BULLETINS,load as stations,AIR,fields
from value_antecedent import parse,match,prepare
from value_lexicon import END as LEXICON
import value_laboratory,value_supplier,value_broadcast,value_ledgerday,value_lexicon
from scipy.stats import rankdata

REGISTER=ROOT/'manifest'
COMPLETED=REGISTER/'complete.json'
METAL=('market','terminal')
EXPLORE=('prior','skill','placebo')
RULES=('global','local','full','single','matched')
ALL=(*EXPLORE,*RULES)
FORMS=('trigger','extent','strict','excerpt')
MINUTE=60
RATES=(.25,.75)
TIME=24
PREDICATE=re.compile(r'\b(rise|rally|up|gain|increase|upward|surge|stronger|jump|fall|drop|decline|selloff|downward|slide|decrease|down)\b',re.I)
UP={'rise','rally','up','gain','increase','upward','surge','stronger','jump'}
EPS=1.e-9
VIEWS=('anonymous','witness')


def spot(text):
    code,minutes=codes(text)
    words=set(w.lower()in UP for w in PREDICATE.findall(text))
    if len(words)!=1 or not code or not minutes:return None
    return code,minutes,(1 if True in words else -1)


def phrases(text):
    status,items=parse(text)
    if status!='query':return ()
    return tuple(sorted(set(s.upper()for s in items if re.fullmatch(r'[+\-]?[a-z]{2,10}',s))))


def hypotheses(t):
    out=defaultdict(list)
    for d in entries():
        if d['task']!=t or d['stopped']or not d['eligible']:continue
        v=d['version'];c=d['focus']
        if d['lane']=='markets':
            key_=spot(d['query'])
            if key_:out[v,c,'market'].append(key_)
        if d['lane']=='phrase':
            q=phrases(d['query'])
            if q:out[v,c,'terminal'].append(q)
    return dict(out)


def point(x,direction,reference):
    # Use one symmetric definition of an exceptional move. An unavailable quote is never a zero.
    a=np.sort(abs(reference[np.isfinite(reference)]))
    if len(a)<MIN:raise ValueError('insufficient historical coverage')
    size=abs(x);rank=(a.searchsorted(size,'left')+a.searchsorted(size,'right'))/(2.*len(a))
    signed=x*direction
    event=np.where(signed>0.,rank,0.)
    return np.where(np.isfinite(x),event,np.nan)


def tape(t,ix):
    u=data(t);clock=u['times'];active=u['source']!='support'
    for code in sorted(set(MARKET).union(additional())-set(REGULAR)):
        quotes,when=stamped(code,clock)
        for duration in CAPS:
            m=duration//5
            recent=quotes[:,-1];old=quotes[:,-1-m]
            ts=when[:,-1];before=when[:,-1-m]
            assert np.all(ts[active]<clock[active])
            ok=active&(ts>0)&(before>0)&(ts>before)
            if ok[ix].sum()<MIN:continue
            change=np.where(ok,100.*np.log(recent/old),np.nan)
            ts=np.where(ok,ts,0)
            both=np.stack([point(change,k,change[ix])for k in (1,-1)],axis=1)
            raw=np.where(np.isfinite(both),both>=RATES[1],np.nan)
            refs=np.array([digest([code,int(a),float(b),int(c),float(d)])if yes else ''
               for a,b,c,d,yes in zip(before,old,ts,recent,ok,strict=True)])
            yield dict(kind='market',topic=code+' '+str(duration)+' minutes',name=code,anchor=duration,
                  tags=['rise','fall'],sent=ts,refs=refs,
                  fields=dict(extent=both,trigger=raw,strict=raw,excerpt=raw))


def valid(group,a,b):
    return max(0,min(b,group['b'])-max(a,group['a']))


def release(r,a,b,mode):
    if not r:return None
    ok=False;result_={}
    for g in r['groups']:
        if mode=='excerpt'and (g['kind']=='initial'or not a<=g['a']<b):continue
        length=valid(g,a,b)
        if not length:continue
        ok=True
        for name,_ in fields(g['body']):
            result_[name]=max(result_.get(name,0.),length/(b-a)if mode=='extent'else 1.)
    return result_ if ok else None


def outlook(t,ix):
    u=data(t)
    for port in AIR.get(t,()):
        src=stations(port)
        ts=np.array([r['ts']if r else 0 for r in src]);refs=np.array([r['sha']if r else ''for r in src])
        views={};words=[]
        for mode in FORMS:
            left=u['start']if mode=='strict'else u['times']
            readings=[release(r,a,a+DAY,mode)for r,a in zip(src,left,strict=True)]
            if mode=='trigger':
                freq=Counter(key for i in ix if readings[i]is not None for key in readings[i])
                # Never inspect future vocabulary. Every issued term in the prefix is available.
                words=sorted(freq)
            views[mode]=np.array([[v.get(k,0.)for k in words]if v is not None else [np.nan]*len(words)for v in readings])
        yield dict(kind='terminal',topic=port+' complete terminal outlook',name=port,anchor=TIME,
                   tags=words,sent=ts,refs=refs,fields=views)


def matched(card,c,v,h):
    family=card['kind'];labels=card['tags']
    if family=='market':
        possible=h.get((v,c,family),[])
        return [j for j,q in enumerate((1,-1))if (card['name'],card['anchor'],q)in possible]
    q=set(w for option in h.get((v,c,family),[])for w in option)
    return [j for j,k in enumerate(labels)if k in q]


def historical(t,options,h):
    metrics=defaultdict(list);local={}
    for r in options:
        count,skill=prepare(r['fields']['trigger'][h['ix']],h['context'],h['p'],h['y'])
        for i,w in enumerate(r['tags']):
            if count[i]<2:continue
            metrics[r['kind'],w].append(skill[i])
            local[r['topic'],w]=skill[i]
    common={k:np.mean(v,axis=0)for k,v in metrics.items()}
    return common,local


def candidates(card,c,h,common,local):
    q={v:matched(card,c,v,h)for v in EXPLORE}
    def ranked(shared):
        scores=[]
        for j,w in enumerate(card['tags']):
            x=local.get((card['topic'],w))
            if x is None:continue
            value=x[c]if not shared or card['kind']=='market'else common[card['kind'],w][c]
            scores.append((float(value),j))
        return [j for score,j in sorted(scores,reverse=True)if score>EPS]
    a,b=ranked(True),ranked(False)
    width=1 if card['kind']=='market'else 6
    q.update(single=a[:1],full=a,local=b[:width],matched=a[:len(q['skill'])],**{'global':a[:width]})
    return q


def compile_(t):
    u=data(t);h,_=history(t,'fit');m=state(t,'cal')['p'].shape[-1]
    opts=[]
    for func in (outlook,tape):opts.extend(func(t,h['ix']))
    common,local=historical(t,opts,h)
    authored=hypotheses(t)
    text=[];store_={};meta=[]
    for j,r in enumerate(opts):
        for c in range(m):
            choices=candidates(r,c,authored,common,local)
            meta.append(dict(receipt=j,topic=r['topic'],kind=r['kind'],name=r['name'],anchor=r['anchor'],
                        tags=r['tags'],focus=c,choices=choices))
        x=r['sent'];ok=x>0
        assert np.all(x[ok]<u['times'][ok])and np.array_equal(ok,r['refs']!='')
        store_[str(j)+'_sent']=x;store_[str(j)+'_refs']=r['refs']
        for k,values in r['fields'].items():
            assert not np.isfinite(values[~ok]).any()
            store_[str(j)+'_'+k]=values
        text.append(dict(task=t,j=j,topic=r['topic'],kind=r['kind'],reports=int(ok.sum()),
                  first=int(ok[h['ix']].sum()),instruments=len(r['tags'])))
    store_['ids']=u['ids']
    return meta,store_,text


def settings():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),proposals=sha(DEST),
        sources=sha(FEEDS),primary=sha(BULLETINS),preflight=sha(STAMP),variants=list(ALL),
        rates=list(RATES),terms=list(FORMS),market=[sha(original(x))for x in sorted(MARKET)],
        helpers=[sha(Path(x.__file__))for x in (value_laboratory,value_supplier,value_broadcast,value_lexicon)])


def build():
    f=COMPLETED;tic=monotonic();cfg=settings()
    if f.exists():
        for t in TASKS:load(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};summary=[]
    for t in TASKS:
        note=f.parent/(t+'.json');p=note.with_suffix('.npz')
        if not note.exists():
            clock=monotonic();meta,pack,rows=compile_(t)
            if not p.exists():save_npz(p,**pack)
            else:
                with np.load(p,allow_pickle=False)as saved:
                    for k,v in pack.items():np.testing.assert_equal(saved[k],v)
            publish(note,dict(cfg=cfg,meta=meta,rows=rows,hash=sha(p),seconds=monotonic()-clock,utc=utc()))
        x=read(note);assert x['cfg']==cfg and sha(p)==x['hash']
        files[t]=sha(note);summary.extend(x['rows'])
        print(utc(),t,len(x['rows']),len(x['meta']),round(monotonic()-tic,2))
    publish(f,dict(cfg=cfg,files=files,summary=table(f.with_suffix('.csv'),summary),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def load(t):
    info=read(COMPLETED);note=COMPLETED.parent/(t+'.json');p=note.with_suffix('.npz');x=read(note)
    assert x['cfg']==info['cfg']==settings()and sha(note)==info['files'][t]and x['hash']==sha(p)
    with np.load(p,allow_pickle=False)as src:pack=dict(src)
    np.testing.assert_array_equal(pack['ids'],data(t)['ids'])
    return x['meta'],pack


if __name__=='__main__':ArgumentParser().parse_args();build()

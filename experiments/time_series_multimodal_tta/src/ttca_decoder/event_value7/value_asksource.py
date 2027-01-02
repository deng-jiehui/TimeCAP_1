"""Commit the intended data service before phrasing a measurement. Expose search failures as training cases."""
from value_queryscope import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,Counter,base,DIRECTIONS,FOLDER,LIBRARY,CATALOG,
    FIT,RECEIPT,fit,data,menu,tally,codes,old,last,eligible,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,
    PAID,HIDDEN,MOVED,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,ENOUGH,PREMIUM,MAXIMUM,TOL)
from value_twinask import (MAIN as IDEAS,SIGN as WRITTEN,LEVELS,MOTIVE,prepare,write,jobs_path,done_path,vi,
       query,plan,intro,signature,storage,META,REVISION,LIMIT,clean)
import value_queryscope as scope
import re

LEARN=FOLDER/'instructions'
MAIN=LEARN/'target.json'
SIGN=LEARN/'drafts.json'
REWRITE='repair'
INVITE=('Use the history to propose a specific external event worth checking or abandon the idea. '
    'Each S entry describes what one service actually measures. Several eligible versions or locations '
    'are averaged after removing the part expected from our prior. We can ignore a reading or not buy it. '
    'Give one free question about the chosen service using 2 to 16 English words, prefixed by its S number. '
    'If an important event cannot be checked, write NEW followed by a free search to investigate next. '
    'Write STOP when no question is worth pursuing. Only one line.')
PHRASE=('Commit to exactly one available measurement expected to test your idea. Each M number already '
        'specifies a field and a direction. Choose the direction that favors the FIRST outcome. Generate '
        '2 to 14 English search words that will find that specific field within the service. '
        'The engine cannot see the intended M number or outcome. Output M number then search words only, '
        'or NEW followed by a different discovery query if unsupported, or STOP to keep the forecast.')
REPAIR=('The matching engine did not see your intended measurement. Make a new free 2 to 16 word English '
        'search phrase to distinguish the intended observable from the result. Keep the measurement, '
        'service and direction. Use words only without any reference number, or STOP.')
FORMAT=('Earlier paid-style simulation, only for opportunities to make that correction. The three numbers '
    'are reduction in squared probability loss (positive is good), corrected votes and spoiled votes '
    '(averaged over model seeds). Zero is the payoff to keeping our forecast. ? means concealed. '
    'Earlier utility is required for the menu but does not guarantee future utility.')


@lru_cache(1)
def old_drafts():
    saved=read(WRITTEN);assert saved['digest']==digest(saved['rows'])
    return {(v['t'],v['slot']):v for v in saved['rows']if v['arm']==BOTH}


@lru_cache(6)
def institutions(t):
    fields=menu(t)['fields']
    groups=list(dict.fromkeys(v['category']for v in fields));result={}
    for n,tag in enumerate(groups,1):
        j=[i for i,v in enumerate(fields)if v['category']==tag]
        entities=list(dict.fromkeys(x for i in j for x in fields[i]['sources']))
        key=fields[j[0]]['source']
        more=(' (group of '+str(len(entities))+', including '+', '.join(entities[:4])+')'
                    if len(entities)>1 else '')
        result[n]=dict(name=key+more,fields=j)
    return result


@lru_cache(60)
def possibilities(t,a,b):
    v=codes(t,a,b)
    allowed=tally(t)['paid'][v]
    return {n:[int(k)for k in v[j['fields']].ravel()if tally(t)['paid'][k]]
         for n,j in institutions(t).items()if allowed[j['fields']].any()}


def archive(t,r):return possibilities(t,r['a'],r['b'])


def lessons(t,r,ids,mode):
    assert mode in LEVELS
    x=tally(t)
    facts=np.stack([x[k][ids]for k in ('gain','fixes','harms','seen','touched')],axis=1)
    if mode==MOVED:facts=np.roll(facts,max(1,len(ids)//2),axis=0)
    return {j:('?'if mode==HIDDEN else f'{g:+.2f}/{a:.1f}/{b:.1f} on {int(m)} used of {int(n)}')
            for j,(g,a,b,n,m)in zip(ids,facts)}


def describe(t,k):
    h=menu(t);r=h['actions'][k];v=h['fields'][r['measure']]
    return f"{r['direction'].upper()} {v['metric']}"


def initial(t,r,i,mode):
    d=archive(t,r)
    if not d:return ''
    earlier=old_drafts()[t,int(i)]
    seen=earlier['topic']or 'passed'
    match=earlier['matched']or 'no field'
    lines=[*intro(t,r),'Last proposal: '+seen+'. Top catalogue result: '+match+'.',
           'Change an unsupported idea instead of using an unrelated result.',FORMAT,
           'Examples with qualified directions. The realized observation must be unusual given the prior.']
    feedback=lessons(t,r,[k for ids in d.values()for k in ids],mode)
    for n,ids in d.items():
        obj=institutions(t)[n]
        lines.append('S'+str(n)+' '+obj['name'])
        lines.extend(describe(t,j)+' '+feedback[j]for j in ids)
    return '\n'.join(lines+[INVITE])


def phrase(v,mode):
    if v['service']<0:return ''
    t=v['t'];n=v['service'];ids=archive(t,v)[n]
    lines=[*intro(t,v),'Question: '+v['topic'],'Scope: '+institutions(t)[n]['name'],FORMAT,
            'Directions refer to departures from the expected reading under the base forecast.']
    feedback=lessons(t,v,ids,mode)
    lines.extend('M'+str(j)+' '+describe(t,j)+' '+feedback[j]for j in ids)
    return '\n'.join(lines+[PHRASE])


def jobs():
    return {t:{i:({mode:initial(t,r,i,mode)for mode in LEVELS}if archive(t,r)else {})
                   for i,r in plan(t).items()}for t in TASKS}


def drafts():
    d={t:{i:{}for i in plan(t)}for t in TASKS}
    for v in themes():
        for name,(h,k)in SCHEME.items():
            if h==v['mode']and v['service']>=0:
                d[v['t']][str(v['slot'])][name]=phrase(v,k)
    return d


def parse(raw,prefix,allowed):
    s=' '.join(raw.strip().strip('`"').split()).strip('. ')
    if s.lower()=='stop':return 'stop',-1,''
    test=re.fullmatch(r'(?:'+prefix+r'\s*(\d+)|(NEW))\b[\s|:\-]+(.+)',s,re.I)
    if not test:return 'malformed',-1,''
    why,text=clean(test[3])
    if why!='ok':return 'malformed',-1,''
    if test[2]:return 'discover',-1,text
    i=int(test[1])
    if i not in allowed:return 'unknown',-1,text
    return 'ok',i,text


def score(t,ids):
    h=data(t)[1]
    a=h['can']
    from value_purchases import value
    w=np.ones((1,len(a)))
    gain=value(h['gain']*a,h['delta']*a,h['active'],w)[0][0]
    return sorted(ids,key=lambda j:(-gain[j],j))


def numerical(t,r):
    d=archive(t,r)
    if not d:return 'unavailable',-1,''
    ranking=score(t,[j for v in d.values()for j in v])
    j=ranking[r['aim']%len(ranking)]
    n=next(k for k in d if j in d[k])
    return 'numeric',n,describe(t,j)


def config(step):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
          temperature=0.,top_p=1.,system=digest(base.SYSTEM),payoff=sha(RECEIPT),library=sha(CATALOG),
          previous=[sha(IDEAS),sha(WRITTEN)],first=sha(MAIN)if step!=TOPIC else '',step=step,
          levels={k:list(v)for k,v in SCHEME.items()},parents=[sha(Path(m.__file__))for m in (scope,old,last)])


@lru_cache(4)
def run(step,physical=None,only=False):
    fit()
    f=jobs_path(LEARN,step)
    batch=prepare(LEARN,step,config(step),jobs if step==TOPIC else drafts)
    meta=read(f)
    print(utc(),step,meta['size'],meta['distinct'],meta['longest'],flush=True)
    if not only:return write(done_path(LEARN,step),f,batch,config(step),physical)


def proposed():
    a=run(TOPIC)
    for t in TASKS:
        for i,r in plan(t).items():
            d=archive(t,r)
            for mode in (*LEVELS,STATS):
                raw=''
                if mode==STATS:why,n,v=numerical(t,r)
                elif not d:why,n,v='unavailable',-1,''
                else:
                    raw=a[t][i][mode]
                    why,n,v=parse(raw,'S',d)
                yield r|dict(t=t,slot=int(i),mode=mode,proposal=raw,status=why,topic=v,service=n)


@lru_cache(1)
def themes():
    f=MAIN;cfg=config(TOPIC)|dict(transcript=sha(done_path(LEARN,TOPIC)))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        rows=list(proposed())
        publish(f,dict(cfg=cfg,rows=rows,table=table(f.with_suffix('.csv'),rows),
               digest=digest(rows),utc=utc()))
    z=read(f)
    assert cfg==z['cfg']and z['digest']==digest(z['rows'])and z['table']==sha(f.with_suffix('.csv'))
    return z['rows']


def requested():
    a=run(TEXT)
    for v in themes():
        t=v['t'];n=v['service']
        for name,(mode,k)in SCHEME.items():
            if mode!=v['mode']:continue
            why,j,terms='no_topic',-1,''
            raw=''
            if n>=0:
                raw=a[t][str(v['slot'])][name]
                why,j,terms=parse(raw,'M',archive(t,v)[n])
            yield v|dict(arm=name,writer=k,words=raw,decision=why,intended=j,terms=terms)


@lru_cache(1)
def phrases():
    f=SIGN;cfg=config(TEXT)|dict(transcript=sha(done_path(LEARN,TEXT)))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        rows=list(requested())
        publish(f,dict(cfg=cfg,rows=rows,table=table(f.with_suffix('.csv'),rows),
               digest=digest(rows),utc=utc()))
    z=read(f)
    assert cfg==z['cfg']and z['digest']==digest(z['rows'])and z['table']==sha(f.with_suffix('.csv'))
    return z['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TOPIC,TEXT))
    p.add_argument('stage',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='prepare':run(a.step,only=True)
    elif a.stage=='compute':
        assert a.physical is not None
        run(a.step,a.physical)
    elif a.step==TOPIC:print(utc(),Counter((v['mode'],v['status'])for v in themes()))
    else:print(utc(),Counter((v['arm'],v['decision'])for v in phrases()))

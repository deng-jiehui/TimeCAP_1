"""Remove the name in the old receipt, keep the measure. Test strict versus verifiable in-catalog NEW."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_feedbackplan import (ORDERS,METER,TARGET,CYCLES,PREVIOUS,NOTHING,OUTSIDE,feedback,lessons,
        options,display_order,card,best,ranked,by_pair,past,lesson,describe,complete,parse,resolve,
        first,signature_,catalog)
import value_feedbackplan
from value_revising import records,topics,ALL,COST,finish,name
import value_revising

CARRY='intact'
HIDE='anonymous'
IDENTITIES=(CARRY,HIDE)
HERE='found'
PASSES=('strict','literal')


def mask(r,q):
    # Only hide the two occurrences in the old draft/receipt. A newly authored name stays visible.
    if r['answer']<0:return q
    old=lesson(r)[4:6]
    new=['Your first draft: '+r['topic']+' | [hidden]',
         'Archive matched: '+handles(r['t'],r['service'])[0][r['metric']]+' at [hidden]']
    key='\n'.join(old)
    assert key in q and q.count(key)==1
    return q.replace(key,'\n'.join(new),1)


def normalize(q):
    return ' '.join(re.findall('[a-z0-9]+',q.casefold()))


def grammar(raw,metrics,codes,f=NOTHING):
    # Complete coverage, not a substring. No partial, nearest, proxy, other measure, extra
    # condition or alternative subject is permitted for an explicit outside request.
    text=normalize(raw);hits=set()
    for k,m in metrics.items():
        if f>=0 and f!=k:continue
        m=normalize(m)
        if not m:continue
        if f<0 and text==m:hits.add(k)
        for j,aliases in codes.get(k,{}).items():
            for code in aliases:
                unit=normalize(code)
                if not unit:continue
                if f>=0 and text==unit:hits.add(j)
                for joint in (' ',' at ',' in ',' for ',' on ',' of '):
                    if text in (m+joint+unit,unit+joint+m):hits.add(k if f<0 else j)
    return next(iter(hits))if len(hits)==1 else NOTHING


@lru_cache(12)
def directory(t,s):
    m,o=handles(t,s);a=defaultdict(dict)
    for x in memory(t,s)[0]['terms']:
        a[x['metric']][x['id']]=[x['subject'],x['name'],o[x['unit']]]
    return m,a


def recover(t,s,v,f=NOTHING):
    if v['status']!=OUTSIDE:return v['result']
    return grammar(v['terms'],*directory(t,s),f)


def product(w,step):return folder(w)/('anonymous_'+step+'.json')
def code(step):return 'anonymous_'+step
def ident(x,y,z):return '_'.join([x,y,z])
def tag(w,step):return code(step)+'_ordered_'+w


def cfg(w,step):
    data=signature_(w)
    return dict(original=data,version=sha(Path(__file__)),stage=step,old=sha(name(w,step)),
       base=sha(Path(value_revising.__file__)),parent=sha(product(w,METER))if step==TARGET else '')


def work(w,step):
    for (t,i),r in first(w).items():
        for side in ORDERS:
            if step==METER:
                for k in LEVELS:
                    yield t,i,side,k,HIDE,NOTHING,mask(r,describe(r,k,side))
                continue
            for k,(x,y)in SCHEME.items():
                for mode in IDENTITIES:
                    head=headings(w)[t,i,side,x,mode]
                    f=head['literal']
                    if f<0:continue
                    if mode==CARRY and head['result']>=0:continue
                    q=complete(r,y,side,f,head['terms'])
                    yield t,i,side,k,mode,f,mask(r,q)if mode==HIDE else q


def jobs(w,step):
    a={t:{str(i):{}for u,i in first(w)if u==t}for t in TASKS}
    for t,i,side,k,mode,f,q in work(w,step):a[t][str(i)][ident(side,k,mode)]=q
    return a


def run(w,step,physical=None,only=False):
    home=folder(w);params=cfg(w,step);job=code(step)
    batch=prepare(home,job,params,lambda:jobs(w,step))
    f=jobs_path(home,job);r=read(f)
    print(utc(),w,step,r['size'],r['distinct'],r['longest'],flush=True)
    if not only:return write(done_path(home,job),f,batch,params,physical)


@lru_cache(4)
def replies(w,step):
    d=run(w,step)
    rows=[]
    for t,i,side,k,mode,f,q in work(w,step):
        raw=d[t][str(i)][ident(side,k,mode)]
        rows.append(dict(t=t,slot=i,side=side,arm=k,service=first(w)[t,i]['service'],
                         response=raw,metric=f,identity=mode))
    return rows


@lru_cache(4)
def vocabulary(w,step):
    words=value_inquiry.titles(w)
    for v in replies(w,step):
        t,s=v['t'],v['service']
        names={k['subject']for k in memory(t,s)[0]['terms']if k['metric']==v['metric']}
        why,text=parse(v['response'],names)
        if why=='ok':words.add(token(text))
    return sorted(words)


def info(w,step):
    return dict(parameters=cfg(w,step),encoder=vi.EMB.name,terms=digest(vocabulary(w,step)),
           answers=sha(done_path(folder(w),code(step))))


def embed(w,step,physical):
    # Ustc physical RTX 3090 0 -> CUDA 2 and 1 -> CUDA 3. vi checks the visible GPU again.
    assert physical in (0,1)
    with storage():vi.ingest(tag(w,step),vocabulary(w,step),physical,info(w,step))


@lru_cache(4)
def store(w,step):
    f=product(w,step)
    if not f.exists():
        rows=replies(w,step)
        params=info(w,step)|dict(vectors=sha(META/(tag(w,step)+'.json')))
        vec=fetch(tag(w,step),vocabulary(w,step),info(w,step))
        out=[]
        for v in rows:
            r=first(w)[v['t'],v['slot']]
            why,text,j=resolve(r,v['response'],vec,v['metric'])
            out.append(v|dict(status=why,terms=text,result=j))
        publish(f,dict(cfg=params,rows=out,table=table(f.with_suffix('.csv'),out),key=digest(out),utc=utc()))
    a=read(f)
    assert a['cfg']['parameters']==cfg(w,step)and a['key']==digest(a['rows'])and a['table']==sha(f.with_suffix('.csv'))
    assert a['cfg']['answers']==sha(done_path(folder(w),code(step)))
    assert a['cfg']['vectors']==sha(META/(tag(w,step)+'.json'))
    return a['rows']


@lru_cache(2)
def headings(w):
    h={}
    for key_,v in topics(w).items():
        h[key_+(CARRY,)]=v|dict(literal=recover(v['t'],v['service'],v))
        if key_[-1]==STATS:h[key_+(HIDE,)]=v|dict(literal=v['result'])
    for v in store(w,METER):
        key_=v['t'],v['slot'],v['side'],v['arm'],v['identity']
        h[key_]=v|dict(literal=recover(v['t'],v['service'],v))
    return h


@lru_cache(2)
def targets(w):
    out={}
    u=headings(w)
    old=records(w)
    add={(r['t'],r['slot'],r['side'],r['arm'],r['identity']):r for r in store(w,TARGET)}
    for key_,v in old.items():
        t,i,side,arm=key_
        x=SCHEME[arm][0]if arm!=COST else STATS
        for mode in IDENTITIES:
            g=u[t,i,side,x,mode];f=g['literal'];k=key_+(mode,)
            if arm==COST or (mode==CARRY and g['result']>=0):r=v
            elif f<0:r=v|dict(result=NOTHING,terms='',response='',status='skip',metric=NOTHING)
            else:r=add[k]
            assert f==r['metric']
            j=recover(t,r['service'],r,f)if f>=0 else NOTHING
            out[k]=r|dict(strict=r['result']if g['result']>=0 else NOTHING,literal=j)
            if mode==CARRY:assert out[k]['strict']==v['result']
    return out


def report(w,step):
    v=headings(w)if step==METER else targets(w)
    for k in (LEVELS if step==METER else SCHEME):
        for s in dict.fromkeys(r['service']for r in first(w).values()):
            counts=[]
            for mode in IDENTITIES:
                a=[[v[t,i,side,k,mode]for side in ORDERS]
                     for (t,i),r in first(w).items()if r['service']==s]
                for field in ('result'if step==METER else 'strict','literal'):
                    counts.append(sum(r[field]==p[field]>=0 for r,p in a))
            print(k,s,len(a),*counts)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('group',choices=WAVES)
    p.add_argument('step',choices=CYCLES)
    p.add_argument('mode',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1));v=p.parse_args()
    if v.mode in ('prepare','compute'):
        if v.mode=='compute':assert v.physical in (0,1)
        run(v.group,v.step,v.physical,v.mode=='prepare')
    elif v.mode=='embed':embed(v.group,v.step,v.physical)
    else:report(v.group,v.step)

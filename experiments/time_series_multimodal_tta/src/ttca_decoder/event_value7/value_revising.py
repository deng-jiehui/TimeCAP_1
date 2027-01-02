"""Counterbalance option order in both revisions. Reuse identical prompts and freeze each intermediate response."""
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

PAIR=('forward','reverse')
COST='numeric'
ALL=tuple(SCHEME)+(COST,)


def key_(role,v):return role+'_'+v


def name(w,step):return folder(w)/('revised_'+step+'.json')


def jobs(w,step):
    a={t:{str(i):{}for u,i in first(w)if u==t}for t in TASKS}
    if step==METER:
        for (t,i,side,k),q in catalog(w).items():
            a[t][str(i)][key_(side,k)]=q
    else:
        d=topics(w)
        for (t,i),r in first(w).items():
            for side in ORDERS:
                for k,(x,y)in SCHEME.items():
                    h=d[t,i,side,x]
                    f=h['result']
                    if f>=0:
                        a[t][str(i)][key_(side,k)]=complete(r,y,side,f,h['terms'])
    return a


def spec(w,step):
    return signature_(w)|dict(step=step,protocol=sha(Path(__file__)),
           title_key=sha(name(w,METER))if step==TARGET else '')


def run(w,step,physical=None,only=False):
    home=folder(w);params=spec(w,step);f=jobs_path(home,step)
    batch=prepare(home,step,params,lambda:jobs(w,step))
    r=read(f);print(utc(),w,step,r['size'],r['distinct'],r['longest'],flush=True)
    if not only:return write(done_path(home,step),f,batch,params,physical)


@lru_cache(4)
def replies(w,step):
    d=run(w,step)
    headings=topics(w)if step==TARGET else {}
    rows=[]
    for (t,i),r in first(w).items():
        for side in ORDERS:
            for k in (LEVELS if step==METER else SCHEME):
                f=NOTHING if step==METER else headings[t,i,side,SCHEME[k][0]]['result']
                if step==TARGET and f<0:continue
                raw=d[t][str(i)][key_(side,k)]
                rows.append(dict(t=t,slot=i,side=side,arm=k,service=r['service'],response=raw,metric=f))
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


def tag_(w,step):return 'counterbalanced_'+w+'_'+step


def info(w,step):
    return dict(parameters=spec(w,step),encoder=vi.EMB.name,terms=digest(vocabulary(w,step)),
           answers=sha(done_path(folder(w),step)))


def embed(w,step,physical):
    # Ustc only. Physical 0 and 1 are CUDA 2 and 3. Verify 3090 again at model load.
    assert physical in (0,1)
    with storage():vi.ingest(tag_(w,step),vocabulary(w,step),physical,info(w,step))


@lru_cache(4)
def finish(w,step):
    rows=replies(w,step);f=name(w,step)
    cfg=info(w,step)|dict(vectors=sha(META/(tag_(w,step)+'.json')))
    if not f.exists():
        a=fetch(tag_(w,step),vocabulary(w,step),info(w,step))
        out=[]
        for v in rows:
            r=first(w)[v['t'],v['slot']]
            why,text,j=resolve(r,v['response'],a,v['metric'])
            out.append(v|dict(status=why,terms=text,result=j))
        publish(f,dict(cfg=cfg,rows=out,table=table(f.with_suffix('.csv'),out),key=digest(out),utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['key']==digest(a['rows'])and a['table']==sha(f.with_suffix('.csv'))
    return a['rows']


@lru_cache(2)
def topics(w):
    d={(v['t'],v['slot'],v['side'],v['arm']):v for v in finish(w,METER)}
    for (t,i),r in first(w).items():
        k=ranked(r)
        q=handles(t,r['service'])[0].get(k,'')
        for side in ORDERS:
            d[t,i,side,STATS]=dict(t=t,slot=i,side=side,arm=STATS,service=r['service'],
                    response=q,metric=-1,status=STATS if k>=0 else 'stop',terms=q,result=k)
    return d


@lru_cache(2)
def records(w):
    d={(v['t'],v['slot'],v['side'],v['arm']):v for v in finish(w,TARGET)}
    u=topics(w)
    for (t,i),r in first(w).items():
        for side in ORDERS:
            for arm in ALL:
                c=STATS if arm==COST else SCHEME[arm][0]
                f=u[t,i,side,c]['result']
                if f>=0 and arm!=COST:continue
                j=ranked(r,f,False)if f>=0 else NOTHING
                d[t,i,side,arm]=dict(t=t,slot=i,side=side,arm=arm,service=r['service'],metric=f,
                     terms='',response='',status=STATS if j>=0 else 'skip',result=j)
    return d


def report(w,step):
    d=topics(w)if step==METER else records(w)
    for k in dict.fromkeys(key[-1]for key in d):
        v=[(d[t,i,ORDERS[0],k],d[t,i,ORDERS[1],k])for t,i in first(w)]
        for s in dict.fromkeys(r['service']for r,u in v):
            x=[(r,u)for r,u in v if r['service']==s]
            print(k,s,len(x),sum(r['result']==u['result']>=0 for r,u in x),
                  sum(r['result']==u['result']==NOTHING for r,u in x),
                  Counter(y['status']for pair in x for y in pair))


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

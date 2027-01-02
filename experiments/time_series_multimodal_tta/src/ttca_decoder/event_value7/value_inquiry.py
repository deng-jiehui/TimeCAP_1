"""First ask for an observable quantity and where to look for an exception. Neither step reads current answers."""
from value_localized import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_twinask import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
import value_localized,value_twinask
from itertools import permutations
import re

WAVE='common'
APPEND='expanded'
WAVES=(WAVE,APPEND)
DRAFT='draft'
REQUESTS=BANK/'questions'
MOTIVES=('Investigate a warning the existing forecast may have missed.',
         'Look for a local exception to a misleading overall pattern.',
         'Seek early evidence that a previously plausible trend is changing.')
SCOPE={POINT:'Public forecast station matrices. Only snapshots and complete intervals in the target window.',
       AREA:'Public area forecast matrices. Only snapshots and complete intervals in the target window.',
       SECTORS:'US sector funds. Last synchronized hour ending twenty minutes before the decision. '
             'The two halves are thirty minutes each. Cannot establish flows or events after the cutoff.',
       REPORTS:'Previous issued surveillance bulletins. The three last public observations in a series.'}
SCOUT=('Propose an event to investigate using this archive. A search first matches ONE measurement, '
       'then finds ONE specific subject in that column to compare with the report average, if comparable. '
       'All values remain hidden until purchase. Use a checkable idea of your own. '
       'Return only two English search strings separated by a vertical bar. '
       'Left: 3 to 12 words naming the observable event or quantity. '
       'Right: 2 to 10 words identifying one exact subject using its name or code. '
       'Do not invent measurements or multiple places. Write STOP alone if no useful observation. '
       'If the missing evidence is outside this archive, write NEW then an unrestricted search query.')


def folder(w):return REQUESTS/w


def subjects(w,t):
    return [s for s in sources(t)if (s==AREA)==(w==APPEND)]


@lru_cache(14)
def roster(w,t):
    items={}
    if t not in eligible():return items
    order=0
    for s in subjects(w,t):
        m,_=memory(t,s)
        if not m['terms']:continue
        for a,b in permutations(range(len(SPEC[t]['classes'])),2):
            for i in range(len(MOTIVES)):
                items[str(order)]=dict(t=t,slot=order,service=s,a=a,b=b,reason=i)
                order+=1
    return items


@lru_cache(12)
def handles(t,s):
    m,_=memory(t,s)
    fields={};units={}
    for r in m['terms']:
        id_=r['unit'];f=r['metric']
        fields[f]=r['quantity']
        name=(r['subject']+' 'if r['subject']!=r['name']else '')+r['name']
        units[id_]=name
    return fields,units


def setup(r):
    t,s=r['t'],r['service'];c=SPEC[t]['classes']
    return [SPEC[t]['question'],'Current forecast: '+c[r['b']]+'. Alternative to check: '+c[r['a']]+'.',
            MOTIVES[r['reason']],SCOPE[s]]


def compose(r):
    m,o=handles(r['t'],r['service'])
    return '\n'.join([*setup(r),'Measurement index:','; '.join(m.values()),
             'Records:','; '.join(o.values()),SCOUT])


def inventory(w):
    return {t:{i:{DRAFT:compose(r)}for i,r in roster(w,t).items()}for t in TASKS}


def measure(q):
    return 'Reported measure: '+q


def entity(q):
    return 'Report subject: '+q


def token(q):
    return query(q,2)


def parse(raw):
    txt=' '.join(raw.strip().strip('"\x60').split()).rstrip('.')
    if txt.upper()=='STOP':return 'stop','',''
    if txt.upper().startswith('NEW '):
        status,term=clean(txt[4:])
        return ('discover',term,'')if status=='ok'else ('invalid','','')
    if txt.count('|')!=1:return 'invalid','',''
    a,b=[clean(v)for v in txt.split('|')]
    if a[0]!='ok'or b[0]!='ok':return 'invalid','',''
    return 'ok',a[1],b[1]


def config(w):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
        temperature=0.,top_p=1.,system=digest(base.SYSTEM),wave=w,roles=list(MOTIVES),
        inventory={t:[sha(path(t,s)[0])for s in subjects(w,t)]for t in TASKS},
        parents=[sha(Path(m.__file__))for m in (value_localized,value_twinask)])


def run(w,physical=None,only=False):
    home=folder(w);spec=config(w);f=jobs_path(home,DRAFT)
    if not f.exists()and not any(roster(w,t)for t in TASKS):raise RuntimeError('No active service')
    batch=prepare(home,DRAFT,spec,lambda:inventory(w))
    r=read(f);print(utc(),w,r['size'],r['distinct'],r['longest'],flush=True)
    if not only:return write(done_path(home,DRAFT),f,batch,spec,physical)


@lru_cache(2)
def data(w):
    verified=run(w)
    out=[]
    for t in TASKS:
        for i,r in roster(w,t).items():
            raw=verified[t][i][DRAFT]
            state,a,b=parse(raw)
            out.append(r|dict(response=raw,status=state,topic=a,terms=b))
    return out


def titles(w):
    a=set()
    for t in TASKS:
        for s in subjects(w,t):
            m,o=handles(t,s)
            a.update(measure(k)for k in m.values())
            a.update(entity(v)for v in o.values())
    return a


@lru_cache(2)
def vocabulary(w):
    a=titles(w)
    for r in data(w):
        if r['status']=='ok':a.update([token(r['topic']),token(r['terms'])])
    return sorted(a)


def tag(w):return 'issuer_span_queries_'+w


def info(w):
    return dict(parameters=config(w),encoder=vi.EMB.name,terms=digest(vocabulary(w)),
         answers=sha(done_path(folder(w),DRAFT)))


def embed(w,physical):
    # Only ustc physical RTX 3090 0 and 1 (CUDA logical indices 2 and 3); the loader verifies identity.
    assert physical in (0,1)
    with storage():vi.ingest(tag(w),vocabulary(w),physical,info(w))


def fetch(k,words,cfg):
    f=META/(k+'.json')
    assert read(f)['spec']['training']==cfg
    with storage():return vi.check_vectors(words,f)


def rank(options,text,vec,wrap):
    if not text or not options:return []
    canonical=' '.join(text.casefold().split())
    q=vec[signature(token(text))].astype(float)
    def order(j):
        exact=' '.join(options[j].casefold().split())==canonical
        return (-int(exact),-float(q@vec[signature(wrap(options[j]))].astype(float)),int(j))
    return sorted(options,key=order)


def institution(t,s,f,text,vec):
    terms=memory(t,s)[0]['terms'];names=handles(t,s)[1]
    available={r['unit']:r['id']for r in terms if r['metric']==f}
    choice=rank({i:names[i]for i in available},text,vec,entity)
    return available[choice[0]]if choice else -1


def quantitative(t,s,text,vec):
    return (rank(handles(t,s)[0],text,vec,measure)or [-1])[0]


def seal(w):
    rows=data(w)
    f=folder(w)/'initial.json'
    cfg=info(w)|dict(vectors=sha(META/(tag(w)+'.json')))
    if not f.exists():
        vectors=fetch(tag(w),vocabulary(w),info(w))
        out=[]
        for r in rows:
            t,s=r['t'],r['service']
            m=quantitative(t,s,r['topic'],vectors)if r['status']=='ok'else -1
            k=institution(t,s,m,r['terms'],vectors)if m>=0 else -1
            out.append(r|dict(metric=m,answer=k))
        publish(f,dict(cfg=cfg,rows=out,table=table(f.with_suffix('.csv'),out),key=digest(out),utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['key']==digest(a['rows'])and a['table']==sha(f.with_suffix('.csv'))
    return a['rows']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('group',choices=WAVES)
    p.add_argument('mode',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1));v=p.parse_args()
    if v.mode in ('prepare','compute'):
        if v.mode=='compute':assert v.physical in (0,1)
        run(v.group,v.physical,v.mode=='prepare')
    elif v.mode=='embed':embed(v.group,v.physical)
    else:print(Counter(r['status']for r in seal(v.group)))

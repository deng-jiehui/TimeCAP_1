"""Compare the intended measurement with a blind search. Permit one new search, with or without failure details."""
from value_queryscope import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,Counter,base,DIRECTIONS,FOLDER,LIBRARY,CATALOG,
    FIT,RECEIPT,fit,data,menu,tally,codes,old,last,eligible,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,
    PAID,HIDDEN,MOVED,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,ENOUGH,PREMIUM,MAXIMUM,TOL)
from value_twinask import (MAIN as IDEAS,SIGN as WRITTEN,LEVELS,MOTIVE,prepare,write,jobs_path,done_path,vi,
       query,plan,intro,signature,storage,META,REVISION,LIMIT,clean)
import value_queryscope as scope
import re

from value_asksource import (LEARN,MAIN,SIGN,REWRITE,INVITE,PHRASE,REPAIR,FORMAT,
      institutions,possibilities,archive,lessons,describe,jobs,drafts,parse,score,numerical,themes,phrases)
import value_asksource as planner

PROPOSED=LEARN/'initial.json'
FINISHED=LEARN/'grounded.json'
KEY={TEXT:'required_drafts',REWRITE:'required_repair'}
CORRECT='informed'
UNSEEN='concealed'
CONDITIONS=(CORRECT,UNSEEN)


def caption(t,j):
    d=menu(t)['fields'][j]
    return 'Observable condition: '+old.phrase(d)


def index(t,j):return menu(t)['actions'][j]['measure']


def physical_ids(t,n):
    # All fields in this family are searchable, even those with a subsequently unfavorable development history.
    return list(range(len(menu(t)['fields'])))if n<0 else institutions(t)[n]['fields']


def setting():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),limit=LIMIT,revision=REVISION,
          temperature=0.,top_p=1.,system=digest(base.SYSTEM),search=sha(SIGN),history=sha(PROPOSED),
          conditions=list(CONDITIONS),parents=[sha(Path(v.__file__))for v in (planner,old,scope)])


def request(t,v,mode):
    target=index(t,v['intended'])
    assert target!=v['first']and mode in CONDITIONS
    example=caption(t,v['first'])if mode==CORRECT else '?'
    lines=[*intro(t,v),'Question: '+v['topic'],'Scope: '+institutions(t)[v['service']]['name'],
           'Intended: '+caption(t,target),'Prior search: '+v['terms'],
           'Unsuccessful match: '+example,REPAIR]
    return '\n'.join(lines)


def requests():
    d={t:{}for t in TASKS}
    for i,v in enumerate(first_pass()):
        if v['intended']<0 or v['valid']:continue
        d[v['t']][str(i)]={m:request(v['t'],v,m)for m in CONDITIONS}
    return d


@lru_cache(3)
def replies(physical=None,prepare_only=False):
    j=jobs_path(LEARN,REWRITE);spec=setting()
    batch=prepare(LEARN,REWRITE,spec,requests)
    r=read(j)
    print(utc(),REWRITE,r['size'],r['distinct'],r['longest'],flush=True)
    if not prepare_only:return write(done_path(LEARN,REWRITE),j,batch,spec,physical)


def repaired(v,i,mode):
    if v['intended']<0:return 'not_requested',''
    if v['valid']:return 'unchanged',v['terms']
    raw=replies()[v['t']][str(i)][mode]
    if re.match(r'^\s*(?:[MS]\s*\d+|NEW)\b',raw,re.I):return 'invalid',''
    return clean(raw)


@lru_cache(2)
def terms(step):
    items=set()
    for t in TASKS:
        if t not in eligible():continue
        items.update(caption(t,j)for j in physical_ids(t,-1))
    for v in themes():
        if v['service']>=0:items.add(query(v['topic'],2))
    if step==TEXT:
        items.update(query(v['terms'],2)for v in phrases()if v['intended']>=0)
    else:
        for i,v in enumerate(first_pass()):
            for m in CONDITIONS:
                _,s=repaired(v,i,m)
                if s:items.add(query(s,2))
    return sorted(items)


def cfg(step):
    sealed=[sha(SIGN),sha(MAIN),sha(RECEIPT)]
    if step==REWRITE:sealed+=[sha(PROPOSED),sha(done_path(LEARN,REWRITE))]
    return dict(stage=step,inputs=sealed,seed=SEED,terms=digest(terms(step)),embedding=vi.EMB.name,
               code=sha(Path(__file__)),parent=sha(Path(planner.__file__)))


def embed(step,physical):
    assert physical in (0,1)
    # On ustc physical RTX 3090 GPU 0/1 maps to CUDA_VISIBLE_DEVICES=2/3. vi verifies the model and UUID.
    with storage():vi.ingest(KEY[step],terms(step),physical,cfg(step))

@lru_cache(2)
def vectors(step):
    path=META/(KEY[step]+'.json')
    assert read(path)['spec']['training']==cfg(step)
    with storage():return vi.check_vectors(terms(step),path)



@lru_cache(14)
def enc(t,step):return np.stack([vectors(step)[signature(caption(t,j))]for j in physical_ids(t,-1)]).astype(float)


def nearest(x,vec,candidates):
    j=np.asarray(candidates,int)
    if not len(j):return -1
    return int(j[(x[j]@vec).argmax()])


def search(t,step,s,n=-1):
    if not s:return -1
    q=vectors(step)[signature(query(s,2))].astype(float)
    return nearest(enc(t,step),q,physical_ids(t,n))


def first_rows():
    for v in phrases():
        t=v['t'];n=v['service'];intent=v['intended']
        base_=search(t,TEXT,v['topic'],n)if n>=0 else -1
        i=j=a=-1
        if intent>=0:
            i=search(t,TEXT,v['terms'],n)
            j=search(t,TEXT,v['terms'])
            a=index(t,intent)
            assert a in physical_ids(t,n)
        yield v|dict(first=i,wide=j,proposed=a,initial_topic=base_,valid=bool(i>=0 and i==a))


def final_rows():
    for i,v in enumerate(first_pass()):
        t=v['t'];n=v['service'];a=v['proposed']
        u=dict(v)
        for m in CONDITIONS:
            why,s=repaired(v,i,m)
            j=search(t,REWRITE,s,n)if s else -1
            if v['valid']:assert j==v['first']
            wide=search(t,REWRITE,s)if s else -1
            u.update({m+'_status':why,m+'_text':s,m+'_match':j,m+'_unrestricted':wide,
                      m+'_success':bool(j>=0 and j==a)})
        yield u


def save_receipts(f,step,assembler):
    tic=monotonic();spec=cfg(step)|dict(vectors=sha(META/(KEY[step]+'.json')))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        rows=list(assembler())
        publish(f,dict(spec=spec,rows=rows,key=digest(rows),summary=table(f.with_suffix('.csv'),rows),
              utc=utc(),seconds=monotonic()-tic))
    v=read(f);assert v['spec']==spec and v['key']==digest(v['rows'])
    assert v['summary']==sha(f.with_suffix('.csv'))
    return v['rows']


@lru_cache(1)
def first_pass():return save_receipts(PROPOSED,TEXT,first_rows)


@lru_cache(1)
def final():return save_receipts(FINISHED,REWRITE,final_rows)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TEXT,REWRITE))
    p.add_argument('stage',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='embed':embed(a.step,a.physical)
    elif a.stage=='prepare':
        assert a.step==REWRITE
        replies(prepare_only=True)
    elif a.stage=='compute':
        assert a.step==REWRITE and a.physical is not None
        replies(a.physical)
    else:
        seq=first_pass()if a.step==TEXT else final()
        print(utc(),Counter((v['arm'],v['valid']if a.step==TEXT else v[CORRECT+'_success'])for v in seq))

"""Ground free text on historically indexed publishers and compile a measurement without seeing the new issue."""
from value_askwhen import (ROOT,OUT,MARK,SEED,SEEDS,Path,TASKS,SPEC,SCHEMAS,GUIDANCE,WEATHER,PUBLIC,QUOTE,
       utc,read,sha,digest,publish,table,Counter,np,ArgumentParser,lru_cache,monotonic,defaultdict,
       reports,data,SETUP,STYLE,questions,labels,records,clean,w,request,write,REVISION,verify,
       dictionary,SYNTAX,cfg,QUESTIONS,brief,pieces)
from value_index import vi,query,storage,signature,META,DB
from value_shelf import Vectors,sqlite3,closing
from value_recipe import SOURCE
from value_formula import plan,run
import value_askwhen,value_formula

WRITTEN=ROOT/'operators.json'
LINKED=ROOT/'matched.json'
TAG='clocked_issues'
NOTE=META/(TAG+'.json')


def title(key):return key[1]+' '+key[2]


def texts():
    for t,d in questions().items():
        for key in labels(t):yield query(title(key))
        for row in d.values():
            for raw in row.values():
                action,text=w.decode(raw)
                if action=='search':yield query(text)


def params():
    return dict(words=sha(QUESTIONS),program=sha(Path(__file__)),author=sha(Path(value_askwhen.__file__)),
        prefix=cfg(),model=vi.EMB.name,seed=SEED)


def identify(vec,entries,text):
    if not entries:return None
    matrix=np.stack([vec[signature(query(title(k)))]for k in entries])
    v=vec[signature(query(text))]
    scores=matrix@v
    return int(scores.argmax()),float(scores.max())


def find():
    mark();return read(LINKED)


def settings():
    return dict(**params(),vectors=sha(NOTE))


def physical_index(physical):
    # Hard checked inside ingest, on ustc physical GPUs 0,1 are mapped to CUDA 2,3.
    assert physical in (0,1)
    with storage():vi.ingest(TAG,texts(),physical,params())


def mark():
    start=monotonic()
    assert read(NOTE)['spec']['training']==params()
    if LINKED.exists():
        old=read(LINKED)
        assert old['cfg']==settings()and old['sha']==digest(old['tasks'])
        return
    assert not (OUT/'frozen.json').exists()
    tasks={};rows=[]
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        vec=Vectors(db)
        for t,d in questions().items():
            items=labels(t)
            tasks[t]={}
            for focus,variants in d.items():
                details={}
                for key,raw in variants.items():
                    status,text=w.decode(raw)
                    picked=identify(vec,items,text)if status=='search'else None
                    j,score=picked if picked else (-1,None)
                    description=title(items[j]) if j>=0 else ''
                    details[key]=dict(status=status,words=text,index=j,score=score,name=description)
                    rows.append(dict(task=t,role=focus,style=key,**details[key]))
                tasks[t][focus]=details
    publish(LINKED,dict(cfg=settings(),table=table(LINKED.with_suffix('.csv'),rows),
        tasks=tasks,sha=digest(tasks),utc=utc(),seconds=monotonic()-start))
    for k in STYLE:print(k,Counter(r['status']for r in rows if r['style']==k))


@lru_cache(1)
def matches():return find()['tasks']


def translate(t,mode,focus,item):
    c=int(focus.split('/')[0])
    g,issuer,name=labels(t)[item['index']]
    clue=''
    if mode in ('random','feedback'):
        record=records()[t][mode][item['index']]
        assert record['key']==[g,issuer,name]
        clue='\nPast clue (could be spurious): '+brief(record,c)+'.'
    cols=dictionary(g)
    aim=SPEC[t]['classes'][c]
    desc=SOURCE[g]
    if g==GUIDANCE:desc=desc.replace('of the target','after decision time')
    return ('Task: '+SPEC[t]['question']+' Hypothesis: '+aim+'.\nSearch request: '+clean(item['words'])+
          '.\nClosest historic document series: '+clean(item['name'])+'. Type: '+desc+
          '\nFields: '+cols+'.'+clue+'\nReturn STOP for an irrelevant or unsupported request. Otherwise '
          'measure one test of the hypothesis. For just part of a record, prefix the variable by '
          'start_, middle_, or end_ for the first, central, or last third. '+SYNTAX)


def tasks():
    return {t:{role:{k:translate(t,k,role,item)for k,item in row.items()if item['index']>=0}
          for role,row in cases.items()}for t,cases in matches().items()}


def cfg2():
    return dict(**settings(),index=sha(LINKED),grammar=sha(Path(value_formula.__file__)),language=REVISION)


def sliceable(x,mask):
    cols=dict(x)
    for sub,sel in pieces(mask.shape[1]).items():
        if sub=='all':continue
        m=np.zeros(mask.shape[1],bool);m[sel]=True
        for k,v in x.items():cols[sub+'_'+k]=np.where(m[None,:],v,np.nan)
    return cols


def resolve(d,raw):
    matrix=sliceable(d['x'],d['inside'])
    return run(raw,matrix,d['inside'])


@lru_cache(1)
def answers():return verify(WRITTEN,tasks(),cfg2())


def log():
    rows=[]
    for t,variants in matches().items():
        available=reports(t,'from_now')
        for role,row in variants.items():
            for mode,q in row.items():
                k=q['index']
                raw=answers()[t][role].get(mode,'')
                if k<0:
                    status=q['status']
                else:
                    d=available[labels(t)[k]]
                    status,x=resolve(d,raw)
                    if x is not None:status='valid'
                rows.append(dict(task=t,role=role,mode=mode,outcome=status,program=raw,**q))
    dest=WRITTEN.with_suffix('.csv')
    if not dest.is_file():table(dest,rows)
    for k in STYLE:print(k,Counter(r['outcome']for r in rows if r['mode']==k))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('embed','write','audit'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='embed':physical_index(a.physical);mark()
    elif a.stage=='write':
        write(WRITTEN,cfg2(),tasks(),a.physical)
    else:log()

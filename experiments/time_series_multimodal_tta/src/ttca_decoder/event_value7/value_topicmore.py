"""Extend the sealed postings with new words only. Never regenerate a former match or field."""
from value_topicbank import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,SPEC,TRAIN,EARLY,CLOSE,POINT,WX,GROUP,CONTRACT,PAPER,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,COUNT,vi,storage,META,BOOK,VEC,LINK,FINISH,vocab,links,ask,top,
    eligible,services,statements,prior,combine,write_file,archive,receipts)
from value_topicoffer import ROOT_,ADDED,added,OLD,NEW,NEWWORD
import value_topicbank,value_topicoffer

LABEL='directional_exploration'
VECTOR=META/(LABEL+'.json')
APPEND=ROOT_/'complete.json'
FOLDER=ROOT_/'returns'
END=FOLDER/'complete.json'


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,source=sha(ADDED),previous=sha(LINK),
       model=vi.EMB.name,code=[sha(Path(u.__file__))for u in (value_topicoffer,value_topicbank)])


def strings():
    return sorted(set(ask(r['kind'],r['topic'])for r in added()if r['source']==NEW and r['topic']))


def encode(physical):
    assert physical in (0,1)
    # Visible logical 2/3 must be RTX 3090 physical 0/1. The common loader checks UUID before loading.
    with storage():vi.ingest(LABEL,strings(),physical,config())


@lru_cache(1)
def expansion():
    cfg=config()|dict(vectors=sha(VECTOR))
    if not APPEND.exists():
        tic=monotonic()
        menus,items=vocab()
        assert read(VECTOR)['spec']['training']==config()
        with storage():
            vec=vi.check_vectors(items,VEC)
            vec.update(vi.check_vectors(strings(),VECTOR))
        data=[]
        for r,old in zip(added(),links(),strict=True):
            assert all(r[k]==old[k]for k in ('t','slot','a','b','service','arm'))
            direct,scores=old['direct'],old['similarities']
            if r['source']==OLD:
                assert all(r[k]==old[k]for k in ('positive','negative','generated','topic','kind'))
            if r['source']==NEW and r['topic']:
                assert not direct and not scores
                k=r['kind']
                direct,scores=top(k,menus[r['t']][k],r['topic'],vec)
            data.append(r|dict(direct=direct,similarities=scores))
        publish(APPEND,dict(cfg=cfg,data=data,hash=digest(data),table=table(APPEND.with_suffix('.csv'),data),
                            seconds=monotonic()-tic,utc=utc()))
    m=read(APPEND)
    assert m['cfg']==cfg and m['hash']==digest(m['data'])and m['table']==sha(APPEND.with_suffix('.csv'))
    return m['data']


def more(t):
    old=archive(t)[0]
    words={(r['kind'],word)for r in expansion()if r['t']==t and r['result']=='valid'
        for word in r['positive']+r['negative']}
    return [list(u)for u in sorted(words-set(map(tuple,old)))]


@lru_cache(1)
def acquire():
    tic=monotonic();expansion()
    cfg=config()|dict(old=sha(FINISH),supplement=sha(APPEND))
    if not END.exists():
        logs={};counts={}
        for t in TASKS:
            fields=more(t)if t in eligible()else []
            counts[t]=len(fields)
            if not fields:continue
            f=FOLDER/(t+'.json');a=f.with_suffix('.npz')
            if not f.exists():
                assert all(k==PAPER for k,w in fields)
                d,reused=receipts(t,fields)
                write_file(a,d)
                publish(f,dict(cfg=cfg,columns=fields,data=sha(a),reused=reused))
            x=read(f)
            assert x['cfg']==cfg and x['columns']==fields and x['data']==sha(a)
            logs[t]=sha(f)
        publish(END,dict(cfg=cfg,files=logs,terms=counts,seconds=monotonic()-tic,utc=utc()))
    m=read(END);assert m['cfg']==cfg
    return m


@lru_cache(7)
def records(t):
    m=acquire()
    assert t in eligible()
    names,d=archive(t)
    if t not in m['files']:return names,d
    f=FOLDER/(t+'.json');a=f.with_suffix('.npz')
    assert m['files'][t]==sha(f)
    receipt=read(f)
    assert receipt['cfg']==m['cfg']and receipt['data']==sha(a)
    all_=names+receipt['columns']
    assert len(all_)==len(set(map(tuple,all_)))
    with np.load(a,allow_pickle=False)as v:return all_,{k:np.column_stack((x,v[k]))for k,x in d.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('task',choices=('embed','merge'));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.task=='embed':encode(a.physical)
    else:print(utc(),acquire()['terms'])

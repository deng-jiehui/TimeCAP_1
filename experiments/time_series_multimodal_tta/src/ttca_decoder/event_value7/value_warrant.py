"""Act on preflight rejection before paying for evidence. No prompt retries on already answered questions."""
from value_precursor import (ROOT,OUT,MARK,SEED,SEEDS,Path,TASKS,SPEC,SCHEMAS,GUIDANCE,WEATHER,PUBLIC,QUOTE,
       utc,read,sha,digest,publish,table,Counter,np,ArgumentParser,lru_cache,monotonic,defaultdict,
       reports,data,SETUP,STYLE,questions,labels,records,clean,w,request,write,REVISION,verify,
       matches,answers,resolve,WRITTEN,LINKED,cfg2,query,closing,sqlite3,DB,Vectors,signature,title,pieces,
       identify,translate,vi,storage,META,sliceable,run)
from value_issueplan import AUTO,AGENT,FOCUS
import re,value_precursor

TAG='plain_separator_only'
INDEX=META/(TAG+'.json')
CHECK=ROOT/'warrant.json'
EXTENSIONS=ROOT/'programs.json'
COMPARE=re.compile(r'([a-zA-Z0-9.,+*/()_ \t-]+?)\s*(<=|>=|<|>)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))')
OPS={'<':np.less,'>':np.greater,'<=':np.less_equal,'>=':np.greater_equal}


def decode(raw):
    # A document separator copied verbatim from the prompt. It is data, never a command.
    status,text=w.decode(raw)
    if status!='invalid' or raw.count(' | ')!=1:return status,text
    return w.decode(raw.replace(' | ',' '))


def updated():
    for t,d in questions().items():
        for focus,entries in d.items():
            for method,raw in entries.items():
                if decode(raw)!=w.decode(raw):
                    assert matches()[t][focus][method]['index']<0
                    yield t,focus,method,decode(raw)[1]


def cfg():
    return dict(program=sha(Path(__file__)),former=cfg2(),original=sha(WRITTEN),seed=SEED,model=vi.EMB.name)


def embed(physical):
    # Verify the mapped RTX 3090 with the shared embedding routine (physical 0/1 -> logical 2/3).
    assert physical in (0,1)
    with storage():vi.ingest(TAG,(query(q)for t,focus,k,q in updated()),physical,cfg())


@lru_cache(1)
def restored():
    assert read(INDEX)['spec']['training']==cfg()
    changed={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        v=Vectors(db)
        for t,focus,method,text in updated():
            j,sim=identify(v,labels(t),text)
            changed[t,focus,method]=dict(index=j,score=sim,name=title(labels(t)[j]),
                    status='search',words=text)
    return changed


def item(t,focus,k):
    return restored().get((t,focus,k),matches()[t][focus][k])


def variables(t):
    for focus,row in matches()[t].items():
        for k,d in row.items():
            pair=item(t,focus,k)
            if pair['index']>=0:yield focus,k,pair
    for c in range(len(SPEC[t]['classes'])):
        for j,key in enumerate(labels(t)):
            yield str(c)+'/check','source'+str(j),dict(index=j,status='search',name=title(key),
                       words=SPEC[t]['question'])


def prompts():
    work={}
    for t in TASKS:
        a=work[t]={}
        for focus,k,d in variables(t):
            if k in STYLE and (t,focus,k)not in restored():continue
            a.setdefault(focus,{})[k]=translate(t,k,focus,d)
    return work


def settings():return dict(**cfg(),changed=sha(INDEX))


@lru_cache(1)
def more():return verify(EXTENSIONS,prompts(),settings())


def application(t,focus,k):
    if k in STYLE and (t,focus,k)not in restored():return answers()[t][focus].get(k,'')
    return more()[t][focus][k]


def evaluate(d,raw):
    p,x=resolve(d,raw)
    if x is not None:return 'ordinary',x
    match=COMPARE.fullmatch(raw.strip())
    if not match:return p,None
    term,op,v=match.groups()
    if abs(float(v))>1000:return 'format',None
    p,x=resolve(d,term)
    if x is None:return p,None
    return 'comparison',np.where(np.isfinite(x),OPS[op](x,float(v)).astype(float),np.nan)


def describe():
    cfg_=settings()
    if CHECK.exists():
        assert read(CHECK)['cfg']==cfg_ and read(CHECK)['plans']==sha(EXTENSIONS)
        return
    tick=monotonic()
    results=[]
    for t in TASKS:
        bank=reports(t,'from_now')
        for focus,k,d in variables(t):
            key=labels(t)[d['index']]
            raw=application(t,focus,k)
            status,x=evaluate(bank[key],raw)
            results.append(dict(task=t,focus=focus,method=k,group=k if k in STYLE else 'common',
                changed=(t,focus,k)in restored(),program=raw,reader=status,usable=x is not None,**d))
    for g in (*STYLE,'common'):print(g,Counter(r['reader']for r in results if r['group']==g))
    publish(CHECK,dict(cfg=cfg_,plans=sha(EXTENSIONS),outputs=results,
         table=table(CHECK.with_suffix('.csv'),results),digest=digest(results),utc=utc(),seconds=monotonic()-tick))


@lru_cache(1)
def catalogue():
    d=read(CHECK)
    assert d['cfg']==settings()and d['plans']==sha(EXTENSIONS)and d['digest']==digest(d['outputs'])
    return {(r['task'],r['focus'],r['method']):r for r in d['outputs']}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=['embed','write','audit'])
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='embed':embed(a.physical)
    elif a.action=='write':write(EXTENSIONS,settings(),prompts(),a.physical)
    else:describe()

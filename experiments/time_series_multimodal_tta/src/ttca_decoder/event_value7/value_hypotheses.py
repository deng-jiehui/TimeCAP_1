"""Ask for a measurable prediction error witness before choosing a source. Training-only archive."""
from value_teacherlog import (ROOT,VAULT,SEED,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,
    ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,FIELDS,ACTUAL,
    menu,settle,limit,SIGN,SURFACE,TAPE,WEEKLY)
from value_askwhen import (SPEC,SEEDS,history,request,write,REVISION,verify,clean,w,SYSTEM,LIMIT,
     SYNTAX,labels,fixed,relation,MARK,reports)
from value_warrant import evaluate,decode
from value_assimilate import normal
from value_anticipate import center
import value_teacherlog,value_warrant,value_seek,value_formula,re,warnings

STUDY=ROOT/'targets'
PROMPTS=STUDY/'draw.json'
FIRST=STUDY/'summaries.json'
STYLES=('plain','settled','shuffle')
INTENT=('direct','exception')
MIN=24
PATTERN=re.compile(r'(?i)(?:id\s*)?(\d+)\s*[:|,;]\s*(.+)')


def forecast_clock(t):
    d=data(t)
    # Use lengths from the public task definition only.
    return ('the next 24 hours'if SURFACE in {a[0]for a in menu(t)}else
        'the following market session' if TAPE in {a[0]for a in menu(t)}else 'the following week')


def matrix(family,q):
    n,b,k=q.shape
    assert len(FIELDS[family])==k
    return dict(x={name:q[:,:,j]for j,name in enumerate(FIELDS[family])},
                inside=np.isfinite(q).any(-1))


def formula(r):
    text=r.strip().strip(chr(96)+' \t\n')
    if text.upper()=='STOP':return 'stop',-1,''
    m=PATTERN.fullmatch(text)
    if m is None:return 'format',-1,''
    j=int(m[1])-1
    if j<0:return 'format',-1,''
    return 'measure',j,m[2]


def assay(items,raw):
    status,j,expr=formula(raw)
    if status!='measure':return status,-1,'',None
    if j>=len(items):return 'unknown',-1,'',None
    key,x,at=items[j]
    code,y=evaluate(matrix(key[0],x),expr)
    if y is None:return code,j,expr,None
    assert not np.isfinite(y[at==0]).any()
    valid=np.isfinite(y)
    if valid.sum()<MIN or np.ptp(y[valid])<1.e-9:return 'unsupported',j,expr,None
    return 'ok',j,expr,y


def probe(h,x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        average=np.nanmean(x,1)
    raw,valid=normal(average,average[:0])
    r=center(raw,h['context'],h['context'][:0],valid)
    return np.where(valid,r,np.nan)


def explain(t):
    h,z=history(t,'fit')
    now=limit(t,'fit')
    cases=list(settle(t,h['ix'],now))
    p=h['p'];k=p.shape[1]
    uid=h['ix']
    err=np.eye(k)[h['y']]-p
    idx=np.random.default_rng(SEED).permutation(len(p))
    records=[]
    for key,x,stamp in cases:
        f=probe(h,x)
        a=dict(key=list(key),n=int((stamp>0).sum()))
        for label,target in [('settled',err),('shuffle',err[idx])]:
            a[label]=[{name:round(relation(col,v),5)for name,col in zip(FIELDS[key[0]],f.T,strict=True)}
                       for v in target.T]
        records.append(a)
    return dict(ids=digest(h['ids'].tolist()),stop=int(h['end'].max()),cut=now,n=len(uid),records=records)


def settings():
    return dict(code=sha(Path(__file__)),sources=sha(SIGN),inputs=sha(SETUP),seed=SEED,seeds=list(SEEDS),
               min_n=MIN,files=[sha(Path(m.__file__))for m in (value_teacherlog,value_warrant,value_formula)])


def build():
    start=monotonic()
    if not FIRST.exists():
        assert not (OUT/'frozen.json').exists()
        sources={t:explain(t)for t in TASKS}
        assert all(d['stop']<d['cut']for d in sources.values())
        publish(FIRST,dict(cfg=settings(),records=sources,digest=digest(sources),utc=utc(),seconds=monotonic()-start))
    d=read(FIRST);assert d['cfg']==settings()and d['digest']==digest(d['records'])
    return d['records']


def prompt(t,c,mode,aim,stats):
    k=SPEC[t]['classes'][c]
    question=SPEC[t]['question']
    lines=['Question: '+question+' Investigate the answer "'+k+'".',
     'For training only, define one independent witness to check AFTER '+forecast_clock(t)+
     '. It must be measurable in a single historical record. Only past cases will be checked. '
     'Think about what could expose an error in the routine forecast based on '+', '.join(fixed(t))+'.']
    if mode!='plain':
        lines.append('The hints are correlations of an unexpected observation with underpredicting this answer '
                     'in previously settled cases. A negative sign can be useful. Ignore chance matches.')
    for j,item in enumerate(stats['records']):
        family,name,description=item['key']
        row=f'{j+1}: {description} ({family}).'
        if mode!='plain':
            past=item[mode][c]
            v=max(past,key=lambda v:abs(past[v]))
            row+=f' {v} {past[v]:+.2f}, n={item["n"]}.'
        lines.append(row)
    for kind in sorted({r['key'][0]for r in stats['records']}):
        fields=', '.join(k+'='+v for k,v in FIELDS[kind].items())
        lines.append(kind+(' (hourly) 'if kind==SURFACE else ' (one value per field) ')+fields+'.')
    goal='Check the most direct evidence.'if aim=='direct'else (
        'Seek an exception or confounding event that could explain false alarms. Use an interaction if helpful.')
    end=('Use mean(x), min(x), max(x), sum(x), last(x), abs(x), pos(x)=positive part, numbers and + - * /. '
         'No comparisons or conditionals. Always reduce the time series to one number. '
         'Use only this response format: record number, a vertical bar, then one short expression with '
         'field names of that record. For example: 2 | max(field). Reply STOP if none.')
    return '\n'.join(lines+[goal,end])


@lru_cache(1)
def tasks():
    stats=build()
    return {t:{f'{c}/{a}':{s:prompt(t,c,s,a,stats[t])for s in STYLES}
                 for c in range(len(SPEC[t]['classes']))for a in INTENT}for t in TASKS}


def cfg():
    return dict(**settings(),stats=sha(FIRST),llm=REVISION,system=digest(SYSTEM),top_p=1.,
                temperature=0.,limit=LIMIT,generator=sha(Path(value_seek.__file__)))


@lru_cache(1)
def hypotheses():return verify(PROMPTS,tasks(),cfg())


def audit():
    rows=[]
    for t in TASKS:
        h,_=history(t,'fit')
        items=list(settle(t,h['ix'],limit(t,'fit')))
        for focus,choices in hypotheses()[t].items():
            for mode,raw in choices.items():
                status,i,expr,x=assay(items,raw)
                rows.append(dict(t=t,focus=focus,mode=mode,status=status,index=i,formula=expr,response=raw,
                    coverage=0 if x is None else int(np.isfinite(x).sum())))
    for m in STYLES:print(m,Counter(r['status']for r in rows if r['mode']==m))
    if not PROMPTS.with_suffix('.csv').exists():table(PROMPTS.with_suffix('.csv'),rows)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('build','write'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    plan=tasks()
    if a.step=='write':
        # On ustc, physical RTX 3090 0,1 -> logical CUDA 2,3. Writer verifies UUID and type.
        write(PROMPTS,cfg(),plan,a.physical)
        audit()
    else:print(utc(),len(request(plan)[0]),'verification proposals')

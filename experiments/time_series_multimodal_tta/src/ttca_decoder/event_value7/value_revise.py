"""Ask for one correction of a rejected training measurement. Respect every explicit STOP."""
from value_hypotheses import (STUDY,SEED,SEEDS,SETUP,TASKS,OUT,CACHE,Path,read,sha,publish,table,np,
    ArgumentParser,monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,FIELDS,ACTUAL,
    menu,settle,limit,SIGN,SURFACE,TAPE,WEEKLY,SPEC,history,request,write,REVISION,verify,clean,w,SYSTEM,LIMIT,
    labels,fixed,relation,MARK,reports,evaluate,decode,normal,center,STYLES,INTENT,MIN,
    hypotheses,assay,PROMPTS,cfg as previous_cfg)
import value_hypotheses,value_anticipate
from value_anticipate import measurements
from value_assimilate import controls
from value_precursor import title
from value_recipe import dictionary,SCHEMAS
import warnings

REPAIRED=STUDY/'repair.json'
PREFIX=STUDY/'evidence.json'


@lru_cache(7)
def initial(t):
    h,z=history(t,'fit')
    return h,list(settle(t,h['ix'],limit(t,'fit')))


def revise(t,c,raw,key,j,status):
    name=SPEC[t]['classes'][c]
    family,code,title_=key
    cols=', '.join(v+' = '+k for v,k in FIELDS[family].items())
    goal='is not valid'if status=='format'else 'has too few observed values or too little variation'
    return ('Task: '+SPEC[t]['question']+' Case: '+name+'. In past verification records your proposed '
       'calculation "'+raw+'" '+goal+'. Fix it for the same report: '+title_+'. '
       'Valid field names with definitions: '+cols+'. You MUST use one of these exact field names. '
       'Use only mean(x), last(x), max(x), abs(x), min(x), sum(x), + and -. '
       'Reply with only the expression or STOP. Do not return a record number or an explanation.')


@lru_cache(1)
def tasks():
    result={}
    for t in TASKS:
        h,items=initial(t)
        d={}
        for focus,jobs in hypotheses()[t].items():
            q={}
            for mode,raw in jobs.items():
                status,j,*_=assay(items,raw)
                if status in ('format','unsupported','vector') and j>=0:
                    q[mode]=revise(t,int(focus.split('/')[0]),raw,items[j][0],j,status)
            d[focus]=q
        result[t]=d
    return result


def settings():
    return dict(previous=previous_cfg(),code=sha(Path(__file__)),inference=sha(PROMPTS),
            read=sha(Path(value_anticipate.__file__)),seed=SEED)


@lru_cache(1)
def corrections():return verify(REPAIRED,tasks(),settings())


def reply(t,key,mode):
    orig=hypotheses()[t][key][mode]
    d=corrections()[t][key]
    if mode not in d:return orig
    raw=d[mode].strip()
    if raw.upper()=='STOP':return 'STOP'
    _,j,*_=assay(initial(t)[1],orig)
    assert j>=0
    return f'{j+1} | '+raw


def innovation(h,x):
    x=np.asarray(x,float).reshape(len(h['ix']),-1)
    raw,valid=normal(x,x[:0])
    r=center(raw,h['context'],h['context'][:0],valid)
    return np.where(valid,r,np.nan)


def trace(t):
    available=reports(t,'from_now')
    h,items=initial(t)
    panels={}
    for i,source in enumerate(labels(t)):
        doc=available[source]
        stamp=doc['time'][h['ix']]
        assert np.all(stamp<h['times'])
        u=measurements(source,doc,'simple')[h['ix']]
        panels[i]=innovation(h,u)
    p=h['p']
    truth=np.eye(p.shape[1])[h['y']]-p
    perm=np.random.default_rng(SEED).permutation(len(p))
    out=[]
    for focus,row in hypotheses()[t].items():
        for mode in row:
            raw=reply(t,focus,mode)
            status,j,expr,x=assay(items,raw)
            a=dict(t=t,focus=focus,mode=mode,status=status,index=j,expression=expr,
                initial=assay(items,row[mode])[0],repaired=mode in corrections()[t][focus])
            if x is not None:
                target=innovation(h,x).ravel()
                valid=np.isfinite(target)
                a.update(witness=list(items[j][0]),support=int(valid.sum()))
                if mode=='shuffle':
                    target=target[perm];valid=valid[perm]
                a['association']=[relation(target,e)for e in truth.T]
                candidates=[]
                for i,values in panels.items():
                    names=list(available[labels(t)[i]]['x'])
                    attrs=[]
                    for name,v in zip(names,values.T,strict=True):
                        col=v[valid]
                        r=relation(col,target[valid])
                        attrs.append(dict(name=name,n=int(np.isfinite(col).sum()),r=r))
                    best=max(attrs,key=lambda d:abs(d['r']))
                    candidates.append(dict(index=i,measure=best,document=title(labels(t)[i])))
                a['sources']=candidates
            out.append(a)
    return dict(cut=int(limit(t,'fit')),end=int(max(h['end'])),digest=digest(h['ids'].tolist()),rows=out)


def full_cfg():return dict(source=sha(REPAIRED),prior=settings(),clock=sha(SIGN),available=sha(MARK))


@lru_cache(1)
def inventory():
    d=read(PREFIX)
    assert d['spec']==full_cfg()and d['hash']==digest(d['records'])
    assert all(q['end']<q['cut']for q in d['records'].values())
    return d['records']


def build():
    start=monotonic()
    if not PREFIX.is_file():
        assert not (OUT/'frozen.json').exists()
        rows={t:trace(t)for t in TASKS}
        publish(PREFIX,dict(spec=full_cfg(),records=rows,hash=digest(rows),utc=utc(),seconds=monotonic()-start))
    records=inventory()
    for m in STYLES:
        print(m,Counter(r['status']for v in records.values()for r in v['rows']if r['mode']==m))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('build','repair','verify'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='repair':
        # The common writer checks physical RTX 3090 0 -> CUDA 2 and 1 -> CUDA 3.
        plan=tasks()
        write(REPAIRED,settings(),plan,a.physical)
        corrections()
    elif a.step=='verify':build()
    else:print(utc(),len(request(tasks())[0]),'distinct repair prompts')

"""Return directional evidence at two older dates before proposing a short event topic.
The topic cannot specify an executable aggregate. Terms are written by a separate request.
"""
from value_setrevise import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,re,SPEC,PLAN,TRAIN,EARLY,ROOT,POINT,WX,GROUP,CONTRACT,PAPER,
    COLUMNS,TYPES,LOCK,REVISION,SYSTEM,LIMIT,prior,combine,eligible,plan,output,fixed,FIELDS,
    TRUE,ABSENT,SHIFT,ARMS,MIN,TOL,ENOUGH,INITIAL,services,earlier,lookup,note,
    uncorrelated,mechanical)
from value_assimilate import normal
from value_actionloss import control
from value_setdirect import NARRATOR
from value_asksets import DESCRIPTION,frequency
from itertools import permutations
import value_setrevise,value_sethistory,value_assimilate,value_actionloss

AREA=ROOT/'concepts'
PLAN_=AREA/'signals.json'
DRAFT=AREA/'concepts.json'
OPEN='any'
NONCONTENT=('age','size','reports','east','north','coverage','distance')
ALL=(*ARMS,'plain')
PLAIN=ALL[-1]
MARK='Topic: '
TITLE=re.compile(r'^[a-zA-Z0-9 &+,\-/\'.()]+$')
OPERATOR=re.compile(r'\b(?:rate\s+if|percentile|maximum|minimum|fraction|mean|average|std|if|where|'
                   r'count|threshold|at least|and then|greater than|less than)\b',re.I)


def split_times(z):
    early=z['phase']==0
    boundary=z['times'][np.flatnonzero(early)[early.sum()//2]]
    return (early&(z['end']<boundary),early&(z['times']>=boundary))


def evidence(x,p,y):
    # For every class, estimate change of residual outcome per standardized innovation.
    assert len(p)==len(y)==len(x)
    if not x.shape[1]:return np.empty((0,p.shape[1])),np.array([],int)
    g,valid=normal(x,x[:0])
    residual=control(p,p[:0],g,valid)
    v=residual.T@(np.eye(p.shape[1])[y]-p)
    support=(residual**2).sum(0)
    scale=np.sqrt(1.+support)
    return v/scale[:,None],valid.sum(0)


@lru_cache(7)
def statements(t):
    ids,d=earlier(t)
    z=combine(t)
    periods=split_times(z)
    oldest=max(int(z['end'][h].max())for h in periods)
    assert oldest<min(prior(t,TRAIN)['times'])
    assert max(z['end'][periods[0]])<min(z['times'][periods[1]])
    selected=[]
    for k in services(t):
        for c in mechanical(t,k):
            q=lookup(c)
            if q.op!='mean'or q.field in NONCONTENT:continue
            if k==PAPER and not q.field.startswith('@'):continue
            selected.append((k,q.field.removeprefix('@'),ids.index(c)))
    columns=[j for k,f,j in selected]
    period=[]
    for h in periods:
        x=d['value'][z['ix'][h]][:,columns];p=z['p'][:,h].mean(0)
        g,n=evidence(x,p,z['y'][h])
        period.append((g,n))
    scores=np.stack([g for g,n in period],axis=1)
    seen=np.stack([n for g,n in period],axis=1)
    eligible_=(seen>=MIN).all(1)
    report=defaultdict(dict);meta=defaultdict(dict)
    for i,(k,f,j) in enumerate(selected):
        if eligible_[i]:
            report[k][f]=scores[i]
            meta[k][f]=list(map(int,seen[i]))
    return dict(scores=dict(report),support=dict(meta),end=oldest,
         bounds=[[int(z['times'][h].min()),int(z['end'][h].max()),int(h.sum())]for h in periods])


def service_text(k):
    if k==PAPER:return 'Time-stamped recent public announcements, reports or news. Any literal English words.'
    return FIELDS[k]


def terms(t,k,a,b,arm,obj):
    if arm==PLAIN:return ''
    s=obj['scores'].get(k,{})
    words=sorted(s)
    aligned=np.arange(len(words))
    if arm==SHIFT:aligned=uncorrelated(words,aligned,[t,k,'contrast'])
    pieces=[]
    for i,w in enumerate(words):
        c=s[words[int(aligned[i])]]
        assert c.shape[0]==2
        x=c[:,b]-c[:,a]
        phrase=w if arm==ABSENT else f'{w} {x[0]:+.2f}/{x[1]:+.2f}'
        pieces.append(phrase)
    return 'Previously measurable signals: '+', '.join(pieces)+'.'if pieces else ''


def goal(kinds):
    names=', '.join(kinds)
    return ('Choose ONE archive and propose one new event topic that may resolve the question. '
        'First give its archive name ('+names+') then a colon and a short English noun phrase of '
        '2 to 8 words. Describe a mechanism or situation, no measurements, comparisons, field lists, '
        'thresholds or instructions. The search terms will be written later. '
        'Answer in this form only: archive: event topic. You may say STOP.')


def question(t,slot,arm,obj):
    k,a,b=slot['service'],slot['a'],slot['b']
    kinds=services(t)if k==OPEN else (k,)
    names=SPEC[t]['classes']
    parts=[SPEC[t]['question'],DESCRIPTION[frequency(t)],'Already known: '+', '.join(fixed(t))+'.',
        f'Look for evidence favoring "{names[b]}" over "{names[a]}" that adds to the known evidence.']
    if arm in (TRUE,SHIFT):
        parts.append('Each pair below shows earlier/later residual associations in two settled time periods. '
         'A positive value means a high reading tended to support that outcome beyond prior predictions. '
         'A negative value favored the other. Look for consistent evidence. Estimates are noisy.')
    for j in kinds:parts.extend([j+': '+service_text(j),terms(t,j,a,b,arm,obj)])
    return '\n'.join(v for v in parts+[goal(kinds)]if v)


def design(t):
    if t not in eligible():return {}
    choices=(*services(t),OPEN)if len(services(t))>1 else services(t)
    pairs=permutations(range(len(SPEC[t]['classes'])),2)
    cells=[dict(a=a,b=b,service=k)for a,b in pairs for k in choices]
    return {str(i):slot for i,slot in enumerate(cells)}


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),clock=sha(LOCK),inputs=sha(note(INITIAL)),
        scope=sha(PLAN),model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,arms=list(ALL),
        parents=[sha(Path(k.__file__))for k in
          (value_setrevise,value_sethistory,value_assimilate,value_actionloss)])


def prepare():
    tic=monotonic()
    if PLAN_.exists():return proposals()
    jobs={};meta={}
    for t in TASKS:
        cells=design(t)
        obj=statements(t)if cells else None
        jobs[t]={i:{arm:question(t,item,arm,obj)for arm in ALL}for i,item in cells.items()}
        if cells:
            meta[t]=dict(through=obj['end'],periods=obj['bounds'],support=obj['support'],cells=cells,
                 scores={k:{f:v.tolist()for f,v in d.items()}for k,d in obj['scores'].items()})
        print(utc(),t,len(cells),round(monotonic()-tic,1),flush=True)
    publish(PLAN_,dict(spec=config(),meta=meta,jobs=jobs,hash=digest([meta,jobs]),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def proposals():
    m=read(PLAN_)
    assert m['spec']==config()and m['hash']==digest([m['meta'],m['jobs']])
    return m['jobs']


def propose(write=False,physical=None):
    return output(DRAFT,proposals(),dict(source=sha(PLAN_),job=config()),write,physical)


def interpret(raw,candidates):
    text=raw.strip().strip('\x60"').strip().rstrip('.')
    if text.upper()=='STOP':return 'stop','',''
    service,colon,topic=text.partition(':')
    k=service.strip().lower();v=topic.strip().strip('\x60"').strip()
    if not colon or k not in candidates:return 'archive','',''
    if (not 2<=len(v.split())<=8 or not TITLE.fullmatch(v)or OPERATOR.search(v)
            or re.search(r'\b(?:19|20)\d{2}\b',v)):return 'format',k,''
    return 'ready',k,v


def preliminary(raw=None):
    if raw is None:raw=propose()
    for t in TASKS:
        for i,c in design(t).items():
            for arm in ALL:
                candidates=services(t)if c['service']==OPEN else [c['service']]
                value=raw[t][i][arm];status,k,topic=interpret(value,candidates)
                yield dict(t=t,slot=int(i),arm=arm,**c,raw=value,status=status,kind=k,topic=topic)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('plan','write','count'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='plan':prepare()
    elif a.step=='write':propose(True,a.physical)
    else:print(Counter((r['arm'],r['status'])for r in preliminary()))

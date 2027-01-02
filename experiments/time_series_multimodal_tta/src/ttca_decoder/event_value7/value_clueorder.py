"""Rewrite an ungrounded first attempt against an as-of catalogue. A topic and a news phrase remain open."""
from value_daylessons import (np,Path,TASKS,SEED,SEEDS,sha,digest,read,publish,utc,ArgumentParser,
    lru_cache,Counter,re,SPEC,vi,info,context,eligible,prior,first,PROMISE,OFFER,LATER,FOUNDATION,
    TURN,WARMUP,VALID,CHECK,CLOSE,FINAL,part,offset,TRAIN,BASE,DEPOT,decode,
    PRESET,PROPOSE,lookup,programs,schema,table,monotonic,invoke,interface,jobs_path,done_path,
    FIXED,HIST,DUAL,WHOLE,THEME,CLAUSE,bank,learned,checkpoint,canonical)
from value_dayblind import UNAIDED,outcomes
from value_daychoices import PILOT,signature_,arrange
from value_eventchange import scope,labels,READY,FINISH,LABEL
from value_signalresponse import PRICES
import value_dayblind,value_daydraft,value_daylessons,value_eventchange,value_signalresponse

FOLDER=BASE/'contracts'
STORE=DEPOT/'contracts'
NAME='grounded'
PUBLIC='news'
FIELD='meter'
DECLINE='stop'
JUDGE='orientation'
PHASES=(TURN,VALID,CHECK,CLOSE,FINAL)
MENU=FOLDER/'directory.json'
RULES=('Audit a suggested search BEFORE paying for any result. Your goal is new evidence that could '
  'distinguish the first outcome from the second. A similar title need not answer a question. Check the specific object, unit, time span and quantity. '
  'Do not search for the eventual answer or simply repeat a series already used. You can discard the '
  'suggestion and investigate any recent external development, including something outside this list. '
  'An optional quantitative check must be an actual published observation or outlook, not an invented '
  'answer. Prefer one if useful. Specify the object O and its exact available measurement M. State F if '
  'an unusually HIGH value would favor the FIRST outcome over the second or S for the SECOND over the '
  'first. Specify a related topic and write an independent news search phrase that could check the '
  'mechanism, without pretending to know any result. If no meaningful check exists you may seek news '
  'alone or stop. Return ONE English line only. Formats:\n'
  'O<number> M<number> F or S | event topic | relevant search phrase\n'
  'NEWS | event topic | relevant search phrase\n'
  'STOP\n'
  'Use a single letter F or S, no "or". Both text parts must be distinct. Use 2 to 12 words per '
  'search phrase, no dates, outcome labels, quotes or explanation.')


def build(md,valid):
    objects=[];variables=[];groups={};keys={};loc=[]
    for n,v in enumerate(md):
        if not valid[n]:continue
        obj=v['service']+' '+v['subject']
        metric=v['quantity']
        if obj not in objects:objects.append(obj)
        if metric not in variables:variables.append(metric)
        first,second=objects.index(obj)+1,variables.index(metric)+1
        code=f'O{first} M{second}'
        assert code not in keys
        keys[code]=n
        groups.setdefault(first,[]).append(second)
        loc.append(n)
    return dict(objects=objects,metrics=variables,lookup=keys,offers=[groups[k+1]for k in range(len(objects))],
                positions=loc)


def ranges(values):
    parts=[]
    for v in sorted(values):
        if parts and parts[-1][1]+1==v:parts[-1][1]=v
        else:parts.append([v,v])
    return ','.join(str(i)if i==j else str(i)+'-'+str(j)for i,j in parts)


def display(d):
    group={}
    for i,w in enumerate(d['objects']):
        key=ranges(d['offers'][i]);group.setdefault(key,[]).append(f'O{i+1} {w}')
    lines=['Past publication catalogue. No current values or availability are shown.']
    for name,objects in group.items():
        lines.append('Objects supporting M numbers '+name+': '+' / '.join(objects))
    lines.append('Measures: '+' / '.join(f'M{i+1} {v}'for i,v in enumerate(d['metrics'])))
    return '\n'.join(lines)


def catalogue(t):
    z=prior(t,WARMUP);a=prior(t,TURN)
    assert z['end'].max()<a['times'].min()
    md,h=bank(t);names,j=scope(t)
    idx={uid:i for i,uid in enumerate(h['ids'])}
    # Entity and measurement must have actually had an accessible release in A, before B.
    pos=np.array([idx[u]for u in z['ids']])
    np.testing.assert_equal(h['times'][pos],z['times'])
    x=h['x'][pos][:,j];stamp=h['stamp'][pos][:,j]
    assert np.all((stamp==0)==~np.isfinite(x)) and np.all(stamp<z['times'][:,None])
    ok=(stamp>0).any(0)
    d=build([md[l]for l in j],ok)
    assert bool(d['lookup'])==(t in eligible())
    return d|dict(through=int(z['end'].max()),sources=[names[k]for k in d['positions']])


@lru_cache(1)
def menu():
    cfg=dict(catalogue=sha(FINISH),training=sha(PRICES),phase=WARMUP,code=sha(Path(__file__)))
    if not MENU.exists():
        rows={t:catalogue(t)for t in TASKS}
        publish(MENU,dict(cfg=cfg,tasks=rows,digest=digest(rows),utc=utc()))
    d=read(MENU);assert d['cfg']==cfg and d['digest']==digest(d['tasks'])
    return d['tasks']


def parse(raw,d):
    text=canonical(raw).strip('" \x60.')
    item=dict(raw=raw,field=-1,code='',axis=0,topic='',phrase='')
    if text.casefold()=='stop':return item|dict(status=DECLINE)
    if text.count('|')!=2:return item|dict(status='format')
    name,topic,words=map(str.strip,text.split('|'))
    state,u,v=decode(topic+' | '+words)
    if state!='ok':return item|dict(status=state)
    if name.upper()==PUBLIC.upper():return item|dict(status=PUBLIC,topic=u,phrase=v)
    fit=re.fullmatch(r'O(\d+)\s+M(\d+)\s+([FS])',name,re.I)
    if not fit:return item|dict(status='code')
    x,y,f=fit.groups()
    key=f'O{x} M{y}'
    if key not in d['lookup']:return item|dict(status='unavailable')
    return item|dict(status=FIELD,field=d['lookup'][key],code=key,axis=1 if f.upper()=='F'else -1,
                 topic=u,phrase=v)


@lru_cache(3)
def vectors(s):
    if s==FOUNDATION:
        return lookup(PROPOSE,s,schema,programs)
    if s==LATER:
        return lookup(PILOT,s,signature_,arrange)
    raise ValueError(s)


@lru_cache(7)
def matrix(t):
    return np.stack([labels()[vi.signature(v)]for v in menu()[t]['sources']])


def nearest(names,mat,q):
    if q is None:return 'No complete request to match.'
    assert len(names)==len(mat)
    return names[int((mat@q).argmax())]


@lru_cache(3)
def old(s):
    if s==FOUNDATION:return first()
    return outcomes(s)


def starter(t,s,i):
    z=info(t,s)
    row=old(s)[t][str(z['ids'][i])]
    role=OFFER if s==FOUNDATION else UNAIDED
    attempt=row[role]
    plans,emb=vectors(s)
    assert plans[t]['ids'][i]==z['ids'][i]
    a=plans[t]['work'][i][WHOLE if s==FOUNDATION else UNAIDED]
    assert bool(a)==(attempt['status']=='ok')
    key=vi.signature(a)if a else None
    term=nearest(menu()[t]['sources'],matrix(t),emb[key]if key else None)
    return ['Untrusted earlier draft: '+attempt['raw'][:210],
            'Closest catalogue entry to the draft (unverified, possibly wrong): '+term]


def proposal(t,k,j,memo):
    s=part(k)
    z=info(t,s)
    assert menu()[t]['through']<z['times'][j]
    prompt=context(t,z,j)+starter(t,s,j)+memo+[display(menu()[t]),RULES]
    return '\n'.join(prompt)


def initial():
    out={t:{}for t in TASKS}
    for t in TASKS:
        if t not in eligible():continue
        z=info(t,FOUNDATION)
        for j in offset(t,TURN):
            out[t][str(z['ids'][j])]={NAME:proposal(t,TURN,j,[])}
    return out


def config():
    menu()
    return interface(FOUNDATION)|dict(program=sha(Path(__file__)),phase=TURN,seed=SEED,
        dictionary=sha(MENU),suggestion=sha(PROMISE),index=sha(READY),
        original=sha(checkpoint(PROPOSE,FOUNDATION)),versions=[sha(Path(m.__file__))for m in
          (value_eventchange,value_daydraft,value_daylessons,value_signalresponse)])


def unpack(s,cfg,assembler,dest):
    if not dest.exists():
        tic=monotonic()
        raw=invoke(s,cfg,assembler)
        rows={};totals={}
        for t,batch in raw.items():
            rows[t]={uid:{role:parse(line,menu()[t])for role,line in a.items()}for uid,a in batch.items()}
            totals[t]=dict(Counter(q['status']for a in rows[t].values()for q in a.values()))
            print(t,totals[t],flush=True)
        publish(dest,dict(cfg=cfg,rows=rows,digest=digest(rows),counts=totals,
                 parent=sha(done_path(BASE,s)),seconds=monotonic()-tic,utc=utc()))
    a=read(dest)
    assert a['cfg']==cfg and digest(a['rows'])==a['digest'] and a['parent']==sha(done_path(BASE,s))
    return a['rows']


def step(k):return 'clue_'+k
def path(k):return FOLDER/k/'questions.json'
def baseline():return unpack(step(TURN),config(),initial,path(TURN))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=[0,1])
    r=p.parse_args()
    if r.action=='finish':baseline()
    else:
        assert (r.physical is not None)==(r.action=='compute')
        invoke(step(TURN),config(),initial,r.physical,r.action=='prepare')

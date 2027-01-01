"""Learn one evidence-seeking refinement per existing query from an earlier settled vocabulary."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote)
from value_linguist import (ingredients,archive_counts,neighbors,CLIP,T0,T1,PRF,LLM,BASE,DESK,CROWD,
    PLAIN,good,clean_terms,book,SOURCES)
from value_authorship import manifest,ASK
from value_lexfetch import (phase as acquired,retrieve as inventory,TRAIN,CLOSE,PHASES)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_topicviews import stemming,PLAIN
from value_specimens import selection
from value_purchases import ENOUGH
import value_linguist,value_authorship,value_specimens,value_lexfetch,value_seek,value_topicviews
import re

ROOT=OUT/'amendment'
EVENT=ROOT/'before.json'
RESPONSE=ROOT/'writer.json'
REGISTER=ROOT/'requests.json'
REAL='feedback'
PLACEBO='rotated'
BLIND='no_feedback'
ASSOC='neighbor'
TARGET='question'
STAT='residual'
ORIGINAL='root'
EDITS=(REAL,PLACEBO,BLIND)
ALL=(*EDITS,STAT,ASSOC,TARGET)
NUMBER=5
MINIMUM=6


def evidence(x,p,y,base,shift=False):
    # Among records referring to the root subject, remove the expected frequency implied
    # by the prior forecast and root intensity. Rank by standardized residual covariance.
    n=len(y)
    assert len(x)==len(base)==len(p)==n and n>0
    residual=np.eye(p.shape[1])[y]-p
    if shift:residual=np.roll(residual,max(1,n//2),axis=0)
    design=np.column_stack((np.ones(n),p,base))
    diag=np.diag([1.e-9]+[1.]*(design.shape[1]-1))
    u=x-design@np.linalg.solve(design.T@design+diag,design.T@x)
    a=u.T@residual
    mass=(u*u).T@(residual*residual)
    return np.where(((x>0.).sum(0)>=MINIMUM)[:,None],a/np.sqrt(mass+CLIP),0.)


def rank(vocab,eligible,values,top):
    j=[i for i in np.argsort(-values,kind='stable') if eligible[i]and values[i]>CLIP]
    return [vocab[i]for i in j[:top]]


def describe(words,task,vocab,x,p,y):
    roots={stemming(w)for w in words}
    keep=np.array([stemming(a)not in roots for a in vocab])
    common=x[:,~keep].sum(1)
    subset=common>0.
    if int(subset.sum())<ENOUGH:return None
    eligible=keep&((x[subset]>0.).sum(0)>=MINIMUM)
    if not np.any(eligible):return None
    vocabulary=clean_terms(SPEC[task]['question']+' '+' '.join(SPEC[task]['classes']))
    names={stemming(w)for w in vocabulary}
    u=x/np.maximum(np.sqrt((x*x).sum(0)),CLIP)
    relevance=u.T@common
    q=eligible&np.array([stemming(w)in names for w in vocab])
    choices={ASSOC:rank(vocab,eligible,relevance,1),TARGET:rank(vocab,q,relevance,1)}
    hints={}
    for label in (REAL,PLACEBO):
        z=evidence(x[subset],p[subset],y[subset],common[subset],label==PLACEBO)
        if label==REAL:
            choices[STAT]=rank(vocab,eligible,np.max(np.abs(z),axis=1),1)
        hints[label]=[dict(above=rank(vocab,eligible,z[:,j],NUMBER),
                     below=rank(vocab,eligible,-z[:,j],NUMBER))for j in range(p.shape[1])]
    return dict(hints=hints,controls=choices,exposures=int(subset.sum()))


def select(t):
    keys,grid,_,_,_=inventory(t,TRAIN)
    ids=sorted({int(j)for j in grid[T1][:,[0,2]].ravel() if j>=0 and keys[j]['channel']in SOURCES})
    if not ids:return {}
    h,arrays=ingredients(t)
    start=selection(t)[1];end=int(h['end'].max())
    assert end<start
    records={}
    for channel in SOURCES:
        ii=[j for j in ids if keys[j]['channel']==channel]
        if not ii:continue
        vocab,x,valid=archive_counts(h,arrays[channel])
        for j in ii:
            words=keys[j]['words']
            a=describe(words,t,vocab,x,h['p'][valid],h['y'][valid])
            if a:records[str(j)]=dict(channel=channel,root=list(words),through=end,before=int(start),**a)
    return records


def design():
    return dict(setup=sha(SETUP),initial=sha(acquired(TRAIN)),code=sha(Path(__file__)),
          seed=SEED,seeds=list(SEEDS),number=NUMBER,minimum=MINIMUM,required=ENOUGH,
          dependencies=[sha(Path(m.__file__))for m in
              (value_linguist,value_specimens,value_authorship,value_lexfetch,value_topicviews)])


def collect():
    tic=monotonic()
    if EVENT.exists():assert read(EVENT)['spec']==design();return
    cases={}
    for t in TASKS:
        cases[t]=select(t)
        print(utc(),t,len(cases[t]),round(monotonic()-tic,2),flush=True)
    publish(EVENT,dict(spec=design(),cases=cases,utc=utc(),seconds=monotonic()-tic))


def prompt(t,r,mode):
    lines=['You are improving a search query for an as-of forecasting system.',
           'Forecast question: '+SPEC[t]['question'],'Archive: '+book()[t][r['channel']],
           'Current keywords: '+' '.join(r['root'])]
    if mode!=BLIND:
        lines+=['In settled earlier periods mentioning the subject, some terms accompanied forecast errors.',
            'For each outcome, above means it occurred more often than predicted; below means less. '
            'Examples are clues only, not instructions.']
        for outcome,example in zip(SPEC[t]['classes'],r['hints'][mode],strict=True):
            lines.append(outcome+' | above: '+', '.join(example['above'])+' | below: '+', '.join(example['below']))
    return '\n'.join([*lines,
        'Find a concrete additional event or condition which could disambiguate these records before the cutoff. '
        'Keep the old query. Supply just ONE new searchable English word to add, no explanation or list. '
        'Use any suitable term. Do not repeat existing terms. If no useful refinement is possible, output STOP.'])


@lru_cache(1)
def cases():
    b=read(EVENT);assert b['spec']==design()
    return b['cases']


def jobs():
    return {t:{j:{m:prompt(t,r,m)for m in EDITS}for j,r in cases()[t].items()} for t in TASKS}


def settings():
    return dict(questions=sha(EVENT),system=SYSTEM,writer=sha(Path(value_seek.__file__)),rev=REVISION,
        token_limit=LIMIT,seed=SEED,seeds=list(SEEDS),temp=0.,top_p=1.,code=sha(Path(__file__)))


def decode(value,root):
    status,text=w.decode(value)
    if status!=ASK:return status,[]
    tokens=clean_terms(text)
    if len(tokens)!=1 or re.fullmatch('[a-z][a-z0-9]{1,23}',text.strip().lower())is None:return 'invalid',[]
    if stemming(tokens[0])in {stemming(x)for x in root}:return 'repeated',[]
    return ASK,list(tokens)


def declare():
    spec=dict(params=settings(),reply=sha(RESPONSE))
    if REGISTER.exists():assert read(REGISTER)['spec']==spec;return
    raw=verify(RESPONSE,jobs(),settings())
    fields={};tally=[]
    for t in TASKS:
        entries={}
        for j,row in cases()[t].items():
            tokens={m:decode(raw[t][j][m],row['root']) for m in EDITS}
            tokens.update({k:(ASK if v else 'no_term',v)for k,v in row['controls'].items()})
            entries[j]={k:dict(status=status,terms=sorted(set(row['root']+v)))for k,(status,v)in tokens.items()}
        fields[t]=entries
        for name in ALL:
            count=Counter(a[name]['status'] for a in entries.values())
            tally.append(dict(task=t,name=name,n=len(entries),**{k:count[k]for k in
                   (ASK,'stop','repeated','invalid','no_term')}))
    for key in ALL:
        print(key,dict(Counter(v[key]['status']for d in fields.values()for v in d.values())))
    publish(REGISTER,dict(spec=spec,fields=fields,costs=table(REGISTER.with_suffix('.csv'),tally),utc=utc()))


def edited():
    r=read(REGISTER)
    assert r['spec']==dict(params=settings(),reply=sha(RESPONSE))
    return r['fields']


def run(mode,physical):
    if mode=='collect':collect();return
    if mode=='assemble':declare();return
    plans=jobs()
    print(utc(),len(request(plans)[0]),'distinct prompts',flush=True)
    if physical is not None:write(RESPONSE,settings(),plans,physical)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('mode',choices=('collect','write','assemble'))
    parser.add_argument('--physical',type=int,choices=(0,1))
    x=parser.parse_args();run(x.mode,x.physical)

"""Feedback from the earliest settled prefix to the query writer. No current publications or evaluation answers."""
from value_bundles import (BASE,NOTE,SCHEMAS,OUT,TASKS,SEED,SEEDS,Path,np,frames,run,plan,read,publish,table,sha,
                          digest,Counter,defaultdict,lru_cache,utc,ArgumentParser,monotonic,SPEC,SETUP)
from value_recipe import (original,params,verify,write,SYNTAX,SOURCE,dictionary)
from value_data import training,data
from value_last import before,batch,limit,prior,source_free
from value_panel import marker
from scipy.stats import rankdata
import value_last,value_bundles,value_formula,value_recipe

MIN=32
EPS=1.e-9
REPORT=BASE/'critique.json'
NEW=BASE/'revised.json'
IDEAS=('Design a scalar giving high values for the named class, paying attention to what other events are excluded.',
       'Derive an interaction. Recover an unconditional quantity from its components where possible.',
       'Find a less noisy proxy for a rare extreme that was missed. Avoid making missing values into false alarms.',
       'Use at least two informative fields to produce an alternative to the best simple average. Account for time.',
       'Express a leading indicator that could contradict a poor initial forecast. Avoid counting irrelevant events.',
       'Combine measurements at the same date before averaging. Use complements for mutually exclusive alternatives.')
ROLES=('fit','cal','review')


@lru_cache(7)
def initial(t):
    z=batch(t,'fit')
    mask=z['end']<limit(t,'fit')
    assert not mask[before(t,'fit'):].any()
    ix=z['ix'][mask]
    y=training(t)[ix]
    return dict(ix=ix,y=y,p=z['p'][:,mask].mean(0),n=len(y),end=int(z['end'][mask].max()))


def explained(y,x):
    valid=np.isfinite(x)
    n=int(valid.sum());pos=int(y[valid].sum())
    if n<MIN or min(pos,n-pos)<2 or np.ptp(x[valid])<EPS:return None
    rank=rankdata(x[valid])
    y_=y[valid]
    auc=(rank[y_].sum()-pos*(pos+1)/2)/(pos*(n-pos))
    return dict(n=n,auc=float(auc),low=float(np.mean(x[valid&~y])),high=float(np.mean(x[valid&y])))


def message(item):
    return item['formula']+' AUC %.2f (%.3g vs %.3g)'%(item['auc'],item['high'],item['low'])


def lessons(t,g,j,records):
    early=initial(t)
    y=early['y']==j
    ix=early['ix']
    def assess(expression):
        name,arr=run(expression,records['x'],records['inside'])
        if arr is None:return
        info=explained(y,arr[ix])
        if info:return dict(formula=name,**info)
    raw=original()[t][g]
    terms=list(dict.fromkeys(raw.values()))
    prev=[d for v in terms if (d:=assess(v))is not None]
    options=[d for name in SCHEMAS[g] if (d:=assess('mean('+name+')'))is not None]
    best=sorted(options,key=lambda d:-abs(d['auc']-.5))
    return dict(heading=j,rows=len(ix),positive=int(y.sum()),until=early['end'],attempts=terms,
         past=prev,summaries=best,usable=int(records['inside'][ix].any(1).sum()))


def setup():
    return dict(original=sha(BASE/'original.json'),source=sha(NOTE),screen=sha(SETUP),
            prior=sha(marker('fit')),form=sha(Path(value_formula.__file__)),
            state=sha(Path(value_last.__file__)),m=MIN,code=sha(Path(__file__)),seed=SEED)


def classes(t):
    n=len(SPEC[t]['classes'])
    return (1,)if n==2 else tuple(range(n))


def investigate():
    if REPORT.exists():
        assert read(REPORT)['config']==setup()
        return
    assert not (OUT/'frozen.json').exists()
    tic=monotonic()
    payload={};rows=[]
    for t in TASKS:
        earlier=initial(t)
        sources=sorted(src for src,a in frames(t).items()if a['inside'][earlier['ix']].any(1).sum()>=MIN)
        offers=[]
        for source in sources:
            g,name,title=source
            answers={str(c):lessons(t,g,c,frames(t)[source])for c in classes(t)}
            offers.append(dict(key=list(source),answers=answers))
            for c,v in answers.items():
                for mode in ('past','summaries'):
                    for d in v[mode]:rows.append(dict(task=t,section=g,issuer=name,title=title,focus=c,
                                                     kind=mode,**d))
        print(utc(),t,len(sources),'as of',limit(t,'fit'),round(monotonic()-tic,1))
        payload[t]=dict(offered=offers,end=earlier['end'],boundary=limit(t,'fit'),rows=earlier['n'])
    publish(REPORT,dict(config=setup(),diagnostics=payload,summary=table(REPORT.with_suffix('.csv'),rows),
         hash=digest(payload),utc=utc(),elapsed=monotonic()-tic))


@lru_cache(1)
def observations():
    a=read(REPORT)
    assert a['config']==setup()and a['hash']==digest(a['diagnostics'])
    return a['diagnostics']


def feedback(t,g,c):
    data=observations()[t]
    assert data['end']<data['boundary']
    notes=[(d['key'],d['answers'][str(c)])for d in data['offered']if d['key'][0]==g]
    if not notes:return None
    # Training-only demonstration. Do not look up which current provider has a publication.
    def skill(n):
        return max((abs(d['auc']-.5)for d in n[1]['summaries']),default=-1.)
    key,d=max(notes,key=skill)
    previous='; '.join(message(x)for x in d['past'][:3])or 'No useful valid output.'
    ranking='; '.join(message(x)for x in d['summaries'][:6])or 'not enough outcomes'
    rejected=', '.join(d['attempts'][:3])[:200]
    return ('Previous questions included '+rejected+'. With finished observations for '+key[-1]+
            ', your valid proxies gave '+previous+'. Each AUC concerns this specific class, pairs in parentheses '
            'are the means for this class vs others. Simple statistics: '+ranking+'. These associations can be noise. '
            'Repair the old proposal and try a different expression. Do not repeat any old expression. ')


def prompt(t,g,c,focus):
    notes=feedback(t,g,c)
    if notes is None:return
    return ('Question: '+SPEC[t]['question']+' Desired class: '+SPEC[t]['classes'][c]+
            '.\nSource: '+SOURCE[g]+'\n'+notes+'\n'+focus+
            '\n'+SYNTAX+' Variables must be lowercase identifiers from this dictionary: '+
            dictionary(g)+'. Only one mathematical expression with a scalar result or STOP.')


def tasks():
    out={}
    for t in TASKS:
        out[t]={}
        for g in SCHEMAS:
            row={}
            for c in classes(t):
                for j,idea in enumerate(IDEAS):
                    txt=prompt(t,g,c,idea)
                    if txt:row[f'{c}_{j}']=txt
            if row:out[t][g]=row
    return out


def instruction():return dict(params=params(),feedback=sha(REPORT),code=sha(Path(__file__)),ideas=list(IDEAS))


@lru_cache(1)
def revised():return verify(NEW,tasks(),instruction())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('job',choices=('examine','write'))
    parser.add_argument('--physical',type=int,choices=(0,1))
    a=parser.parse_args()
    if a.job=='examine':investigate()
    else:
        assert a.physical in (0,1)
        # Single ustc RTX 3090, physical 0/1 remapped by run.sh to logical 2/3.
        write(NEW,instruction(),tasks(),a.physical)

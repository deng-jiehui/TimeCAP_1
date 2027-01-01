"""Ask for a concrete counterexample to the current winner. Learn words from past matched mistakes."""
from value_spectra import (SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,publish,save_npz,
     table,sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,state,training,
     posterior,sheets,data,WORDS,frequency,CONTRACT,defaultdict,Counter,SPEC,vote,stats,MOMENTS,shape,
     mark as estimates,EPS,eligible,current,reach,previous,role,moved,brier)
from value_askwhen import (fixed,request,write,verify,REVISION,SYSTEM,LIMIT,w,clean)
from value_fieldwork import GUIDANCE,SPC,VX,PUBLIC,QUOTE,WEATHER
from value_recipe import SYNTAX
from value_warrant import evaluate,decode
from itertools import permutations
import value_spectra,value_seek,value_warrant,value_formula,value_recipe
import re

ROOT=AREA/'cross'
BOOK=ROOT/'past.json'
ASK=ROOT/'requests.json'
MEASURE=ROOT/'measurements.json'
VARIANTS=('catalogue','matched','misplaced','unprompted')
TYPES=('sign','exception')
MARGIN=1.
APPEARANCE={GUIDANCE:'A 24 hour forecast starting now. Probability variables use 0 to 1.',
   WEATHER:'12 hourly observations up to now, oldest first. The last is the most recent.',
   QUOTE:'12 successive hourly summaries of the instrument, oldest first. Returns are in percent.',
   VX:'6 monthly contracts in order of increasing maturity, available from an earlier trading day.',
   PUBLIC:'The 12 most recent public weekly figures as known now, oldest first.',
   SPC:'A single day in a public outlook, overlapping some of the next 24 hours.'}
QUESTION='Write ONE specific free English archive search query in 6 to 18 words. Include issuer or instrument, place and the condition to check. No dates, instructions, explanations, links or quotes. Return just the query or STOP if implausible.'


def cases(t):return tuple(permutations(range(len(SPEC[t]['classes'])),2))


def token(a,b):return f'{a}>{b}'


def closeness(h,a,b):
    # Fractional support of a competing explanation, evaluated at the pre-search distribution.
    p=h['p'].clip(EPS,1.)
    odds=np.log(p[:,b])-np.log(p[:,a])
    x=(odds[:,None]-odds[None,:])/MARGIN
    return np.exp(-.5*x*x)*np.minimum((p[:,a]+p[:,b])[:,None],(p[:,a]+p[:,b])[None])


def difference(v,h,a,b,y):
    # Distinct settled target times. Support is bounded by the smaller number of effective origins.
    left=np.flatnonzero(y==a);right=np.flatnonzero(y==b)
    if min(len(left),len(right))<3:return []
    r=closeness(h,a,b)[left][:,right]
    r*=h['times'][left,None]!=h['times'][right][None,:]
    ok=np.isfinite(v)
    out=[]
    for i in range(v.shape[1]):
        mask=ok[left,i,None]&ok[right,i][None,:]
        w=np.where(mask,r,0.)
        if w.sum()<1.:continue
        u=w.sum(1);q=w.sum(0)
        support=min(float(u.sum()**2/(u@u)),float(q.sum()**2/(q@q)))
        if support<4.:continue
        contrast=np.where(mask,np.sign(v[right,i][None,:]-v[left,i,None]),0.)
        effect=float((w*contrast).sum()/w.sum())
        weight=abs(effect)*np.sqrt(support)
        if weight>0.:out.append(dict(column=i,support=support,effect=effect,weight=float(weight)))
    return sorted(out,key=lambda x:-x['weight'])


def aliases(t):return sorted({r['key'][0]for r in sheets(t)})


def brief(t):
    h,z=history(t,'fit')
    frames=sheets(t)
    pairs={}
    assert max(h['end'])<min(z['times'])
    surf=[shape(d['x'][h['ix']])for d in frames]
    null=np.random.default_rng(SEED).permutation(h['y'])
    for a,b in cases(t):
        record={}
        for name,y in [('matched',h['y']),('misplaced',null)]:
            items=[]
            for j,(d,x)in enumerate(zip(frames,surf,strict=True)):
                rows=difference(x.reshape(len(x),-1),h,a,b,y)
                probes=[]
                for r in rows:
                    u,v=divmod(r['column'],x.shape[2])
                    probes.append(dict(moment=MOMENTS[u],field=d['fields'][v],**r))
                items.append(dict(j=j,key=d['key'],fields=d['fields'],contrasts=probes))
            record[name]=items
        pairs[token(a,b)]=record
    return dict(receipts=digest(h['ids'].tolist()),last=int(h['end'].max()),cut=int(limit(t,'fit')),
          n=len(h['ids']),cases=pairs)


def config():
    return dict(code=sha(Path(__file__)),parent=sha(estimates('fit')),seed=SEED,seeds=list(SEEDS),
            margin=MARGIN,helpers=[sha(Path(m.__file__))for m in (value_spectra,value_seek,value_warrant,
                  value_recipe,value_formula)],model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT,
            instruction=digest(SYSTEM),roles=list(VARIANTS),goals=list(TYPES))


def build():
    if not BOOK.is_file():
        tic=monotonic()
        assert not (OUT/'frozen.json').exists()
        lessons={t:brief(t)for t in TASKS}
        publish(BOOK,dict(cfg=config(),lessons=lessons,hash=digest(lessons),utc=utc(),seconds=monotonic()-tic))
    return lessons_()


@lru_cache(1)
def lessons_():
    log=read(BOOK);assert log['cfg']==config()and log['hash']==digest(log['lessons'])
    return log['lessons']


def heading(t,a,b):
    classes=SPEC[t]['classes']
    return (SPEC[t]['question']+' '+CONTRACT[frequency(t)]+' Regular background includes '+
        ', '.join(fixed(t))+'. The leading decision is "'+classes[a]+'". We are checking the competing outcome "'+
        classes[b]+'". Seek information available by the decision, before the forecast interval. '
        'Never look up the actual outcome. ')


def phrase(p,g):
    side='higher'if p['effect']>0 else 'lower'
    return (side+' '+p['moment']+' of '+WORDS[g][p['field']]+
       f' (contrast {p["effect"]:+.2f}, support {p["support"]:.0f})')


def prompt(t,a,b,key):
    out=[heading(t,a,b)]
    info=lessons_()[t]['cases'][token(a,b)]
    if key!='unprompted':
        samples=info.get(key,info['matched'])
        out.append('Earlier search results, others welcome:')
        if key in info:out.append('For similar forecast odds these readings distinguished the competing outcome from the leader. They can be accidental. Use domain plausibility.')
        for item in samples:
            g,issuer,title=item['key']
            line=issuer+' '+title
            if key in info and item['contrasts']:line+=' | '+phrase(item['contrasts'][0],g)
            out.append(line)
    return '\n'.join(out+[QUESTION])


def syntax(g):
    return APPEARANCE[g]+'\n'+', '.join(k+' = '+v for k,v in WORDS[g].items())+'\n'+SYNTAX


def counter(t,a,b,g,kind):
    candidates=sorted(set(d['key'][-1]for d in sheets(t)if d['key'][0]==g))
    name=SPEC[t]['classes'][b]
    statement=('Describe a direct signal supporting the alternative.'if kind=='sign'else
        'Look for an exception that could invalidate the current winner, even when the usual proxy favors it. '
        'Think about the limiting factor or physical interaction causing that error.')
    return (heading(t,a,b)+' Consider a single '+g+' among '+', '.join(candidates)+'. '+statement+
       ' Write one scalar measurement. It must increase when the evidence for "'+name+
       '" over the leader gets stronger. Negate it if necessary. If the report cannot help, reply STOP.\n'+syntax(g))


@lru_cache(2)
def tasks(step):
    if step=='ask':
        return {t:{token(a,b):{k:prompt(t,a,b,k)for k in VARIANTS}for a,b in cases(t)}for t in TASKS}
    assert step=='measure'
    return {t:{token(a,b)+':'+g:{k:counter(t,a,b,g,k)for k in TYPES}
          for a,b in cases(t)for g in aliases(t)}for t in TASKS}


def destination(step):return ASK if step=='ask'else MEASURE


def cfg(step):return dict(config(),learned=sha(BOOK),step=step)


@lru_cache(2)
def responses(step):return verify(destination(step),tasks(step),cfg(step))


def main(step,physical):
    build()
    steps=('ask','measure')if step=='prepare'else (step,)
    for kind in steps:
        agenda=tasks(kind)
        print(utc(),kind,len(request(agenda)[0]),'prompts',max(len(v)for a in agenda.values()for b in a.values()for v in b.values()))
        if step!='prepare':
            # Shared write checks UUID and actual RTX 3090: physical 0/1 -> logical CUDA indices 2/3.
            write(destination(kind),cfg(kind),agenda,physical)
            if destination(kind).is_file():responses(kind)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('prepare','ask','measure'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();main(a.step,a.physical)

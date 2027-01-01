"""Train the query writer with forecast corrections measured against abstention and delayed issues."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_seek import request,write,w,SYSTEM,REVISION,LIMIT
from value_recipe import verify
from value_casebook import CONTRACT,frequency
from itertools import permutations
import value_foregone,value_seek,value_recipe,re

FOLDER=ROOT/'consult'
PROPOSALS=('novice','titles','gains','scrambled','current','regret')
AUTO=('question','target','experience')
LEVELS=(*PROPOSALS,*AUTO)
N=10
VARIETY=2
HINTS='aligned'


def pair(a,b):return str(a)+'-'+str(b)


def pairs(t):return tuple(permutations(range(len(SPEC[t]['classes'])),2))


def describe(o):return o['title']+' | '+o['text']


def rank(t,s,a,b):
    # The lead and alternative are supplied by the unmodified forecast, never by a label.
    scores=worth(t,s,rule=HINTS)
    x,mask,options=prices(t,s)
    beta=load(t,periods(s)[0])[1]['beta']
    diff=beta[:,b]-beta[:,a]
    size=np.abs(diff)/np.maximum(EPS,np.ptp(beta,axis=1))
    rows=[]
    offered=set();source=Counter()
    for i in np.argsort(-(scores*(1.+size)),kind='stable'):
        if scores[i]<=0:continue
        o=options[i];j=o['receipt']
        key=o['group'],o['code']
        if j in offered or source[key]>=VARIETY:continue
        offered.add(j);source[key]+=1
        rows.append(dict(j=int(i),hint=describe(o),gain=float(x['g'][i]),relevance=float(x['paired'][i]),
                     net=int(x['fix'][i]-x['harm'][i]),direction='high'if diff[i]>0 else 'low',
                     paid=int(x['alter'][i]),stable=bool(mask['stable'][i])))
        if len(rows)>=N:break
    return rows


def evidence(t,s,a,b):
    q=rank(t,s,a,b)
    if not q:return []
    # Same presentation order for real and placebo feedback. Don't leak rank by display position.
    rng=np.random.default_rng(SEED)
    return [q[j]for j in rng.permutation(len(q))]


def heading(t,a,b):
    c=SPEC[t]['classes']
    return (SPEC[t]['question']+' '+CONTRACT[frequency(t)]+' Leading forecast: '+c[a]+
            '. Most plausible alternative: '+c[b]+'. Already have: '+', '.join(fixed(t))+'.')


def brief(t,s,a,b,mode):
    prompt=[heading(t,a,b),'Before issuing this forecast you may seek one additional event report. '
            'Find a plausible quantity and interval where it could change this decision.']
    if mode!='novice':
        rows=evidence(t,s,a,b)
        rng=np.random.default_rng(SEED+1)
        ids=rng.permutation(len(rows))if mode=='scrambled'else np.arange(len(rows))
        if rows:
            prompt.append('Some leads from trying earlier queries, in arbitrary order. Other queries are allowed.')
            if mode not in ('titles',):
                prompt.append('Larger net forecast gains are better. Each alternative was tried on the same decisions.')
                if mode!='gains':
                    prompt.append('Fresh measures gain from using current rather than old material. '
                           'Noisy associations can be accidental. Prefer relevant, reproducible precursors.')
            for row,k in zip(rows,ids,strict=True):
                r=rows[k];txt=row['hint']
                if mode!='titles':
                    txt+=' gain %+.2f'%r['gain']
                    if mode!='gains':
                        txt+=' fresh %+.2f'%r['relevance']
                        txt+=(' consistent'if r['stable']else ' unstable')
                        if mode=='regret':txt+=' net fixes %+d'%r['net']
                prompt.append(txt)
        else:prompt.append('There is no prior lead with confirmed additional value yet.')
    prompt.append('Return ONLY one free English archive search string, 6-20 words, for a specific additional '
       'measurement. Include identifiers or location, time span and quantity if possible. No date or observed '
       'value, score, reasoning, list, or future outcome. If no plausible search can help, return STOP.')
    return '\n'.join(prompt)


@lru_cache(2)
def jobs(s):
    return {t:{pair(a,b):{v:brief(t,s,a,b,v)for v in PROPOSALS}for a,b in pairs(t)}for t in TASKS}


def path(s):return FOLDER/s/'proposals.json'


def config(s):
    return dict(code=sha(Path(__file__)),stage=s,history=sha(ledger(s)),records=sha(DONE),
          methods=list(PROPOSALS),display=N,variety=VARIETY,policy=HINTS,seed=SEED,
          seeds=list(SEEDS),model=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,tokens=LIMIT,
          helpers=[sha(Path(m.__file__))for m in (value_foregone,value_seek,value_recipe)])


@lru_cache(2)
def written(s):return verify(path(s),jobs(s),config(s))


def parse(raw):
    text=clean(raw).strip(chr(96)+' ."')
    if text.upper()=='STOP':return 'stop',''
    # Hours and horizons are necessary to distinguish otherwise identical sources.
    if not 2<=len(text.split())<=36 or len(text)>255 or re.search(
        r'https?://|[{}<>]|(?<!\d)(?:19|20)\d{2}(?!\d)|[\n\r]|\bscore\b',text,re.I):return 'invalid',''
    if not re.search('[A-Za-z]',text):return 'invalid',''
    return 'search',text


@lru_cache(32)
def questions(t,s):
    result_={}
    for a,b in pairs(t):
        key=pair(a,b);items={k:parse(r)for k,r in written(s)[t][key].items()}
        top=rank(t,s,a,b)
        items.update(question=('search',SPEC[t]['question']),target=('search',heading(t,a,b)),
           experience=('search',top[0]['hint'])if top else ('empty',''))
        result_[key]=items
    return result_


def record(s):
    f=path(s);m=f.with_name('parsed.json')
    if m.is_file():
        assert read(m)['input']==sha(f)and read(m)['table']==sha(m.with_suffix('.csv'))
        return
    rows=[dict(task=t,pair=key,method=k,status=v[0],text=v[1])for t in TASKS
          for key,items in questions(t,s).items()for k,v in items.items()]
    counts=dict(Counter(r['status']for r in rows if r['method']in PROPOSALS))
    publish(m,dict(input=sha(f),counts=counts,table=table(m.with_suffix('.csv'),rows),utc=utc()))
    print(utc(),s,counts)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);p.add_argument('job',choices=('prepare','write','parse'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args();s=a.stage
    if a.job=='prepare':print(utc(),s,len(request(jobs(s))[0]),'distinct prompts')
    elif a.job=='write':
        # Caller sets physical 0/1 -> logical 2/3, then the shared loader verifies the RTX 3090 and UUID.
        write(path(s),config(s),jobs(s),a.physical)
        record(s)
    else:record(s)

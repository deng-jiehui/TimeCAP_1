"""Learn queries from resolved forecast errors, without preselecting a current response.

Each service is open for authoring. The model writes a disjunction or stops, and explicit terms are
matched literally to publisher descriptors. The next period will determine which requests to keep.
"""
from value_lexicon import (OUT,HOME,END,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,terms,STATION,ARTICLE,VIEW,MIN,
      LEVELS,MEASURES,MAXIMUM,KEYS,periods,current,FOLLOW,BILLS,prior,performance,KEYS_,previous_indices,score,
      CONTRACT,frequency,re)
from value_seek import write,request,REVISION,SYSTEM,LIMIT
from value_recipe import verify
import value_lexicon,value_seek,value_recipe

SIGN=HOME/'writers.json'
VERSIONS=('blank','trained','scrambled')
BINS=4
MENU=26
WIDTH=7
TOL=1.e-9
SEPARATORS=r'[,;|\n]+'


def series(d):
    # Article and measured series from the same agency are different interfaces.
    return d['kind']+' '+d['service']


@lru_cache(7)
def groups(t):
    g=defaultdict(list)
    for i,r in enumerate(library(t)):g[series(r)].append(i)
    return dict(sorted(g.items()))


def project(c,x,ok,penalty=1.):
    # A weighted ridge conditional mean for each observable. No outcome is needed.
    n,f=c.shape
    mask=ok.astype(float)
    gram=(mask.T@((c[:,:,None]*c[:,None,:]).reshape(n,-1))).reshape(-1,f,f)
    xy=(np.nan_to_num(x)*mask).T@c
    reg=np.diag([1.e-8]+[penalty]*(f-1))
    return np.linalg.solve(gram+reg,xy[...,None])[...,0]


def residual(c,x,test,ok):
    estimated=test@project(c,x,ok).T
    return estimated.clip(0.,1.)


def prepare(x,c,p,y):
    ok=np.isfinite(x);truth=np.eye(p.shape[-1])[y]
    # Directional filter only. This is a training association, not a confidence statement.
    r=np.where(ok,x-residual(c,x,c,ok),0.)
    error=truth-p
    den=np.sqrt(1.+(r*r).T@(p*(1.-p)))
    association=(r.T@error)/den
    return np.nansum(x,axis=0),association


@lru_cache(7)
def feedback(t):
    h,z=history(t,'fit')
    assert h['end'].max()<limit(t,'fit')
    rows=library(t)
    by={}
    for g,idx in groups(t).items():
        # Aggregate by the name used in the reports, not the outcome of the best publisher.
        x=np.column_stack([rows[j]['normal'][h['ix']]for j in idx])
        count,q=prepare(x,h['context'],h['p'],h['y'])
        word=sum((rows[j]['tokens']for j in idx),[])
        ids=defaultdict(list)
        for j,k in enumerate(word):ids[k].append(j)
        rec=[]
        for k,items in ids.items():
            rec.append(dict(term=k,frequency=float(np.mean(count[items])),score=q[items].mean(0)))
        by[g]=sorted(rec,key=lambda a:(-a['frequency'],a['term']))[:MENU]
    return by


def examples(t,g,c,version):
    rows=feedback(t)[g]
    assoc=np.array([r['score'][c]for r in rows])
    if version=='scrambled':
        # Rotate descriptions within a service. Word order and marginal counts stay identical.
        assoc=np.roll(assoc,max(1,len(assoc)//2))
    result_=[]
    for r,v in zip(rows,assoc,strict=True):
        entry=r['term']
        if version!='blank':entry+=' '+format(v,'+.1f')
        result_.append(entry)
    return '; '.join(result_)


def prompt(t,g,c,version):
    rows=library(t);index=groups(t)[g];service=rows[index[0]]
    names=list(dict.fromkeys(str(rows[j]['code'])for j in index))
    spot=SPEC[t]['classes'][c]
    parts=[SPEC[t]['question'],CONTRACT[frequency(t)],'Already used: '+', '.join(fixed(t))+'.',
           'Potential evidence: '+g+'. Issuers include '+', '.join(names[:9])+'.',
           'What should I search in a single report that could specifically favor "'+spot+
           '" even after considering the existing forecast?']
    if service['kind']==STATION:
        parts.append('This is a prospective airport bulletin near the city. A vicinity event can be relevant to the city even if it misses the runway. A light intensity and a different phase are distinct.')
    elif service['kind']==VIEW:
        parts.append('These are measurements, with HIGH or LOW defined by the upper and lower historical quartiles. Preserve the direction word. '+service['title']+'.')
    else:parts.append('These are words in already released articles. Look for concrete, relevant events.')
    if version!='blank':
        parts.append('Signed training clues after controlling for the current forecast, lead and season. Positive favors the desired outcome. Associations can be accidental.')
    parts+=['Common expressions: '+examples(t,g,c,version),
        'Write only one archive query. Include up to six alternatives separated by commas. '
        'An alternative alone must be informative. Prefer precise words or codes as printed, without scores. '
        'No full sentences, reasons or dates. If not meaningful or not applicable, output STOP.']
    return '\n'.join(parts)


def topic(i,c):return str(i)+'/'+str(c)


@lru_cache(1)
def jobs():
    return {t:{topic(i,c):{v:prompt(t,g,c,v)for v in VERSIONS}
              for i,g in enumerate(groups(t))for c in range(len(SPEC[t]['classes']))}for t in TASKS}


def cfg():
    return dict(artifact=sha(END),code=sha(Path(__file__)),prefix='early',menu=MENU,variants=list(VERSIONS),
         seed=SEED,seeds=list(SEEDS),model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT,system=digest(SYSTEM),
         sources=[sha(Path(m.__file__))for m in (value_seek,value_recipe,value_lexicon)])


def parse(raw):
    words=clean(raw).replace(chr(96),'').strip(' .')
    if words.upper()=='STOP':return 'stop',()
    if not words or len(words)>420:return 'invalid',()
    q=[]
    for unit in re.split(SEPARATORS,words):
        piece=unit.strip(' "\'[]*.').casefold()
        if not piece:continue
        if len(piece)>100 or len(piece.split())>10 or not re.fullmatch(r'[\w+()/$% .\-_]+',piece):return 'invalid',()
        if piece not in q:q.append(piece)
    return ('query',tuple(q))if 0<len(q)<=WIDTH else ('invalid',())


def match(word,phrase,kind):
    target=word.casefold()
    if phrase==target:return True
    if kind==ARTICLE:return word in terms(phrase)
    m=re.search(r'\(([^()]+)\)$',target)
    if m and phrase==m[1]:return True
    # Preserve intensities. Do not silently turn RA into -RA or a forecast into an observation.
    if kind==VIEW and (phrase.split()[0]in ('low','high'))and (target.split()[0]!=phrase.split()[0]):return False
    return bool(re.search(r'(?<![\w+\-])'+re.escape(phrase)+r'(?!\w)',target))


@lru_cache(1)
def outputs():return verify(SIGN,jobs(),cfg())


def select(t,i,c,v):
    g=list(groups(t))[i];raw=outputs()[t][topic(i,c)][v];status,parts=parse(raw)
    terms_={word for j in groups(t)[g]for word in library(t)[j]['tokens']
            if any(match(word,w,library(t)[j]['kind'])for w in parts)}
    if not terms_ and status=='query':status='unmapped'
    return status,raw,sorted(terms_)


def check():
    file=SIGN.with_name('written.json')
    if file.exists():
        r=read(file);assert r['generation']==sha(SIGN)and r['summary']==sha(file.with_suffix('.csv'))
        return
    rows=[]
    for t in TASKS:
        for i,g in enumerate(groups(t)):
            for c in range(len(SPEC[t]['classes'])):
                for v in VERSIONS:
                    status,text,linked=select(t,i,c,v)
                    rows.append(dict(task=t,service=g,c=c,version=v,query=text,status=status,matched='; '.join(linked)))
    publish(file,dict(generation=sha(SIGN),summary=table(file.with_suffix('.csv'),rows),utc=utc()))
    print(utc(),len(rows),Counter(r['status']for r in rows))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('op',choices=('prepare','write','check'));p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    if args.op=='prepare':
        print(utc(),len(request(jobs())[0]),'different prompts')
        print(utc(),'longest',max(len(text)for d in jobs().values()for opts in d.values()for text in opts.values()))
    elif args.op=='write':
        # Physical RTX 3090 #0/#1 only via CUDA logical 2/3. hardware() checks name and UUID before loading.
        write(SIGN,cfg(),jobs(),args.physical);check()
    else:check()

"""Map each authored search phrase to one pre-existing catalogue descriptor.

No current value, availability, word presence or outcome can participate in ranking.
Distinct issuers make a literal duplicate unbillable a second time.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_caucus import (OFFICE,PLAN,PREFIX,NUM,DRAWS,REPORTS,TEMPER,support,statistics,
        sort_value,one_per,term,chances,key,pairs,raw,requests)
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
import value_caucus,value_precursor

TAG='event_bundles_rank'
EMBED=META/(TAG+'.json')
RESOLVED=OFFICE/'resolved.json'
OTHER=('question','alternatives')
DENSE='semantic'
FILTER='exact'
MIXED='both'
GROUPS=(MIXED,DENSE,FILTER)
STOP=set('the in for a of and at or a to this that current last over before from first minutes minute hours hour forecast after previous against day next on up'.split())
NUMBERS=re.compile(r'\b([1-9][0-9]{0,3})[ -]?(?:minutes?|mins?|m)\b',re.I)
LITERAL=re.compile(r'(?<![a-z0-9])(?:K[A-Z]{3}|[A-Z]{6})(?![a-z0-9])')


def split(s):
    action,text=w.decode(s)
    if action!='search':return action,[]
    queries=[q.strip(' "\'.,')for q in re.split('[;；]',text)]
    if not queries or len(queries)>NUM or any(not words(q)for q in queries):return 'invalid',[]
    return action,queries


def words(q):
    return set(re.findall(r'[a-z]{2,}|[0-9]+',q.lower()))-STOP


def heading(r):
    return clean(' '.join((r['title'],r['topic'],term(r))))


def requested(t,a,b,v):
    if v=='question':return SPEC[t]['question']
    if v=='alternatives':return SPEC[t]['question']+' '+', '.join(SPEC[t]['classes'][q]for q in (a,b))
    return raw()[t][key(a,b)][v]


def texts():
    for t in TASKS:
        if not pairs(t):continue
        for r in entries(t):yield vectorize(heading(r))
        for a,b in pairs(t):
            for v in (*DRAWS,*OTHER):
                for text in split(requested(t,a,b,v))[1]:yield vectorize(text)


def params():
    return dict(code=sha(Path(__file__)),writer=sha(PLAN),algorithm=sha(Path(value_caucus.__file__)),
         model=vi.EMB.name,seed=SEED,seeds=list(SEEDS),catalogue=sha(BOOK),versions=list(OTHER))


def eligible(q,rows):
    codes={m.group()for m in LITERAL.finditer(q)}
    handles={r['issuer']for r in rows if LITERAL.fullmatch(r['issuer'])}
    assets=codes&handles
    intervals={int(x)for x in NUMBERS.findall(q)}
    direct=np.array([term(r).lower()==q.lower()for r in rows])
    if direct.any():return direct
    # Constrain a named archive feed and literal horizon even if the rest of the phrase is paraphrased.
    prefix=[r['issuer']for r in rows if q.lower().startswith(r['issuer'].lower()+' ')]
    clock=re.search(r'\b([0-9]+) to ([0-9]+)h\b|\bprevious ([0-9]+)(?: hours?)?\b',q,re.I)
    z=np.ones(len(rows),bool)
    for j,r in enumerate(rows):
        if prefix and r['issuer']not in prefix:z[j]=False
        if clock and clock.group().lower()not in term(r).lower():z[j]=False
        names=set(LITERAL.findall(r['issuer']))
        if assets and not assets&names:z[j]=False
        if r['topic']==HARMONIC:
            if intervals and int(r['axis'].split()[0])not in intervals:z[j]=False
            # Do not silently substitute a different known market if the named code was unavailable.
            if codes and not codes&names:z[j]=False
        if r['topic']==ISSUE and any(len(c)==4 for c in codes)and not codes&names:z[j]=False
    return z


def token_score(sources,q):
    q=words(q)
    return np.array([len(q&x)/max(1.,np.sqrt(len(x)*len(q)))for x in sources])


def resolve(t,vectors):
    if not pairs(t):return {}
    rows=entries(t)
    titles=[heading(r)for r in rows];names=[words(term(r))for r in rows]
    lex=[words(x)for x in titles]
    vec=np.stack([vectors[signature(vectorize(x))]for x in titles])
    out={}
    for a,b in pairs(t):
        results={}
        for v in (*DRAWS,*OTHER):
            response=requested(t,a,b,v)
            verdict,pieces=split(response);collect={}
            for query in pieces:
                ok=eligible(query,rows)
                scores=vec@vectors[signature(vectorize(query))]
                freq=token_score(names,query)*.5+token_score(lex,query)*.5
                collect[query]=dict(semantic=scores,exact=freq,both=(scores+freq)*.5,ok=ok)
            details=dict(status=verdict,response=response)
            for style in GROUPS:
                matches=[];issuers=set()
                for q,r in collect.items():
                    z=r[style];mask=r['ok']&(z>0.)
                    n=NUM if v in OTHER else 1
                    order=np.argsort(-z,kind='stable')
                    for j in order:
                        if not mask[j]or rows[j]['issuer']in issuers:continue
                        issuers.add(rows[j]['issuer'])
                        matches.append(dict(query=q,index=int(j),resolved=term(rows[j]),issuer=rows[j]['issuer'],
                                     lexical=float(r['exact'][j]),cosine=float(r['semantic'][j])))
                        n-=1
                        if not n:break
                details[style]=matches
            results[v]=details
        out[key(a,b)]=results
    return out


def cfg():
    assert read(EMBED)['spec']['training']==params()
    return dict(inputs=params(),vector=sha(EMBED),rules=list(GROUPS),index=sha(Path(value_precursor.__file__)))


def build():
    f=RESOLVED;cfg_=cfg();tic=monotonic()
    if f.exists():answers();return
    assert not (OUT/'frozen.json').exists()
    with closing(sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True))as db:
        vec=Vectors(db)
        tasks={t:resolve(t,vec)for t in TASKS}
    listing=[]
    for t,d in tasks.items():
        for pair,sections in d.items():
            for mode,data_ in sections.items():
                listing.append(dict(task=t,pair=pair,mode=mode,status=data_['status'],text=data_['response'],
                       received=len(data_[MIXED]),matches='; '.join(item['resolved']for item in data_[MIXED])))
    publish(f,dict(cfg=cfg_,tasks=tasks,hash=digest(tasks),table=table(f.with_suffix('.csv'),listing),
              utc=utc(),seconds=monotonic()-tic))
    for mode in DRAWS:
        sub=[l for l in listing if l['mode']==mode]
        print(mode,Counter(l['status']for l in sub),sum(l['received']for l in sub))


@lru_cache(1)
def answers():
    r=read(RESOLVED)
    assert r['cfg']==cfg()and digest(r['tasks'])==r['hash']
    return r['tasks']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('action',choices=('embed','resolve'));p.add_argument('--physical',
            type=int,choices=(0,1));a=p.parse_args()
    if a.action=='resolve':build()
    elif a.physical is None:print(utc(),len(set(texts())))
    else:
        # Use physical RTX 3090 0/1 only, remapped to CUDA 2/3 and asserted in vi.ingest.
        with storage():vi.ingest(TAG,texts(),a.physical,params())

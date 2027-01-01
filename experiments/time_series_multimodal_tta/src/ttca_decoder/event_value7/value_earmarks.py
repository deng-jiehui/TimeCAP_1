"""Map independent open subject and search wording to evidence at the time it is requested."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_outline import (HOME,STAGE,PROMPTS,TABLE,THEMES,BRIEFS,PRIOR,PAPERS,CONTEXT,SUBJECTS,ADVICE,
            keys,title,combined,describe,advice,shortlist,samples,FORMAT,ask,tag,jobs,parse,direct)
from value_precursor import vi,query as vectorize,storage,signature,META,DB,Vectors,sqlite3,closing
from value_voices import heading as oldheading,words as oldwords
from value_witnesses import entries as oldentries
from value_speechbank import TOKEN,BLOCK
import value_outline,value_precursor,value_voices

LABEL='observable_contrasts'
EMBED=META/(LABEL+'.json')
RESOLUTION=HOME/'resolved.json'
EXTRA=('question','distinction')
MODES=THEMES+EXTRA
BOUND=32
REGEX=re.compile(r'\b([1-9][0-9]{0,3})[ -]?(?:minutes?|mins?|m)\b',re.I)
SPECIAL=re.compile(r'\bK[A-Z]{3}\b|\b[A-Z]{6}\b')
NOISE=BLOCK|set('forecast forecasts prior current day days recent applicable observation archive field words '
             'minutes result result latest update witness search historical report reports'.split())


@lru_cache(8)
def labels(t):return load(t,STAGE)[0]


def receipt(r):
    if r['kind']==DESCRIPTOR:return r['issuer']+' news archive '+r['term']+' mention share'
    return w.clean(' '.join([r['title'],r['kind'],combined(r)]))


@lru_cache(8)
def docs(t):
    entries=labels(t);old=oldentries(t)
    assert len(entries)>=len(old)
    return [oldheading(old[j]) if j<len(old)else receipt(r)for j,r in enumerate(entries)]


def baseline(t,a,v):
    q=SPEC[t]['question']
    assert v in EXTRA
    detail=' '.join(title(t,a))if v=='distinction'else ''
    return 'search',q,detail


@lru_cache(1)
def initial():
    raw=direct()
    return {t:{tag(a,s):{v:parse(raw[t][tag(a,s)][v])if v in THEMES else baseline(t,a,v)
            for v in MODES}for a in range(len(keys(t)))for s in SUBJECTS}for t in TASKS}


def tokens(q):
    return set(TOKEN.findall(q.lower()))-NOISE


def joined(s,f):
    return w.clean(s+' '+f)


def texts(prompts,full=True):
    for t,items in prompts.items():
        if not items:continue
        if full:
            for desc in docs(t):yield vectorize(desc)
        for p in items.values():
            for state_,g,a in p.values():
                if state_=='search':
                    for v in (g,joined(g,a)):
                        if v:yield vectorize(v)


def plan():
    return dict(script=sha(Path(__file__)),proposals=sha(TABLE),history=sha(indexed(STAGE)),emb=vi.EMB.name,
        groups=list(MODES),seed=SEED,seeds=list(SEEDS),questions=digest(initial()),
        deps=[sha(Path(m.__file__))for m in (value_outline,value_precursor,value_voices)])


def match_literal(q,rows):
    raw=set(SPECIAL.findall(q.upper()))
    # Only an exact identifier that exists in this index acts as a constraint.
    symbols=raw&{r['issuer'].upper()for r in rows if SPECIAL.fullmatch(r['issuer'].upper())}
    periods={int(n)for n in REGEX.findall(q)}
    keep=np.ones(len(rows),bool)
    for j,r in enumerate(rows):
        if symbols and not (set(SPECIAL.findall(receipt(r).upper()))&symbols):keep[j]=False
        if periods:
            times=set(int(n)for n in REGEX.findall(r['axis']))
            if times and times.isdisjoint(periods):keep[j]=False
    return keep


def overlap(phrases,query):
    q=tokens(query)
    return np.array([len(s&q)/np.sqrt(max(1,len(s)*len(q)))for s in phrases])


def flatten(index):
    return list(dict.fromkeys([r['source'] for r in index]))


class Search:
    def __init__(self,t,db):
        self.db=db
        self.keys=labels(t)
        self.terms=[tokens(receipt(r))for r in self.keys]
        self.subject=[tokens(' '.join([r['issuer'],r['title'],r['kind']]))for r in self.keys]
        self.details=[tokens(r['term']+' '+r['axis'])for r in self.keys]
        self.vectors=np.stack([self.db[signature(vectorize(d))]for d in docs(t)])
        self.visible=np.flatnonzero(load(t,STAGE)[1]['excess_n'].ravel()>=MINIMUM)
        self.cache={}

    def score(self,q):
        if q not in self.cache:
            a=overlap(self.terms,q)
            b=self.vectors@self.db[signature(vectorize(q))]
            self.cache[q]=(a+b)*.5
        return self.cache[q]

    def query(self,p):
        status,g,d=p
        if status!='search':return dict(status=status,topic=g,phrase=d,results=[],sources=[])
        phrase=joined(g,d)
        keep=match_literal(phrase,self.keys)
        topic=self.score(g)+overlap(self.subject,g)
        text=self.score(phrase)+overlap(self.details,d)
        value=(topic+text)*.5
        # Pay for a posting only after the target, field and clock have been selected.
        exact=np.array([combined(x).lower()==phrase.lower()for x in self.keys])
        def order(score,filt):
            js=self.visible[filt[self.visible]]
            return js[np.argsort(-score[js],kind='stable')].tolist()
        ranked=order(value+exact,keep)
        publishers=order(topic,match_literal(g,self.keys))
        proposal=flatten([self.keys[j]for j in publishers])
        return dict(status=status,topic=g,phrase=d,results=ranked[:BOUND],sources=proposal[:BOUND],
             top=[dict(j=j,title=combined(self.keys[j]),score=float(value[j]))for j in ranked[:3]])


def resolve(prompts):
    results={}
    with closing(sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True))as db:
        vec=Vectors(db)
        for t,groups in prompts.items():
            if not groups:
                results[t]={};continue
            search=Search(t,vec)
            results[t]={k:{v:search.query(p)for v,p in row.items()}for k,row in groups.items()}
    return results


def publish_(f,cfg,proposals):
    tic=monotonic()
    if f.is_file():
        d=read(f)
        assert d['cfg']==cfg and digest(d['tasks'])==d['sha']and sha(f.with_suffix('.csv'))==d['log']
        return d['tasks']
    assert not (OUT/'frozen.json').exists()
    results=resolve(proposals)
    rows=[]
    for t,items in results.items():
        for k,q in items.items():
            for v,rec in q.items():
                rows.append(dict(task=t,clause=k,version=v,action=rec['status'],topic=rec['topic'],
                     words=rec['phrase'],resolved=' / '.join(x['title']for x in rec['top'])if rec['results']else ''))
    publish(f,dict(cfg=cfg,tasks=results,sha=digest(results),log=table(f.with_suffix('.csv'),rows),
          utc=utc(),seconds=monotonic()-tic))
    print(utc(),len(rows),sum(bool(r['resolved'])for r in rows))
    return results


def config():
    expected=plan()
    assert read(EMBED)['spec']['training']==expected
    return dict(metadata=expected,embedding=sha(EMBED),maximum=BOUND)


@lru_cache(1)
def issued():
    assert RESOLUTION.exists()
    return publish_(RESOLUTION,config(),initial())


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('op',choices=('embed','resolve','check'))
    p.add_argument('--physical',choices=(0,1),type=int)
    a=p.parse_args()
    if a.op=='check':print(utc(),len(set(texts(initial()))))
    elif a.op=='embed':
        # Only 3090 physical 0 or 1 after explicitly remapping to logical 2 or 3 on ustc.
        assert a.physical is not None
        with storage():vi.ingest(LABEL,texts(initial()),a.physical,plan())
    else:publish_(RESOLUTION,config(),initial())

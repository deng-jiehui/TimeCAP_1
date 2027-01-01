"""Keep query identity separate from topic and record identity. Single-field search in a shared catalogue."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices
from value_regional import (HOME,RULES,CURRENT,CAUTION,EURO,DAYS,MIN,COLUMNS,EFFECTS,PHASE1,
    PHASE2,ASSIGN,CHUNK,period,before,desk,cards,mark as archives)
import value_regional
from scipy.special import ndtri
from value_regionalfit import (load as history_,mark as mature,training_data,forward,future,
        MATERIAL,NUMBERS,ERASE,EPS,readout)
from value_leadjudge import (Model,hardware,ExitStack,MODEL_CACHE)
import value_regionalfit,value_leadjudge
from value_jurors import verdict,shortlist,LABELS,heading,MARK as COVERAGE
from value_index import storage,vi,query as vectorize,signature,META
import value_jurors,value_index
from value_editor import (BRAIN,THEME,PHRASE,INK,SELF,BLIND,NOISE,STYLES,SUPPORT,RIVAL,SLOTS,
    BANK,questions,ref,importance,menu,cite,dest as manuscripts,answers)
import value_editor

CODE=re.compile(r'\b[Kk][A-Za-z]{3}\b|\b[A-Z]{2,4}\d[A-Za-z0-9]{1,3}\b')
TOP=3
TASK='question'
PREFIX='regional_question_'
LITERAL='literal'
MIXED='mixed'
MASKS=(TASK,)
EXTRA=3


def plain(t,c):return SPEC[t]['question']+' '+SPEC[t]['classes'][c]


def report(r):
    return heading(r)+' | '+r['field']


def tag(phase):return PREFIX+phase


def embeddings(phase):return META/(tag(phase)+'.json')


def located(phase):return BRAIN/phase/'retrieved.json'


def walk(phase):
    a={typ:answers(phase,typ)for typ in INK}
    for t in TASKS:
        for c,role in questions(t):
            k=ref(c,role)
            for mode in STYLES:
                yield t,c,role,mode,{typ:a[typ][t][k].get(mode,('not_requested',''))for typ in INK}


def items(phase):
    for t in TASKS:
        if t not in informative():continue
        for d in cards(t):yield vectorize(report(d))
        for c in range(len(SPEC[t]['classes'])):yield vectorize(plain(t,c))
    for *_,v in walk(phase):
        for status,text in v.values():
            if status=='search':yield vectorize(text)


def cfg(phase):
    return dict(code=sha(Path(__file__)),manuscripts=[sha(manuscripts(phase,k))for k in INK],
                book=sha(archives(CURRENT)),system=digest(SYSTEM),seed=SEED,stage=phase,model=vi.EMB.name,
                encoder=sha(Path(value_index.__file__)),writers=sha(Path(value_editor.__file__)))


def embed(phase,physical):
    if physical is None:
        print(utc(),phase,len(set(items(phase))),flush=True)
        return
    # Physical 0 or 1 -> CUDA 2 or 3, with model type and UUID checked again by the embedding loader.
    with storage():vi.ingest(tag(phase),items(phase),physical,cfg(phase))


def resolve(text,status,book,titles,fields,vec,vectors):
    r=dict(status=status,text=text,index=-1,matched=[],scores=[],cosine=[],overlap=[])
    if status!='search':return r
    v=vectors[signature(vectorize(text))]
    sim=vec@v
    lexical=token_score(titles,text)
    focus=token_score(fields,text)
    ranks=.5*sim+.25*(lexical+focus)
    keep=(lexical>0.)&(sim>0.)
    # A literal station, bulletin office or ticker already in this catalogue binds the search.
    # Do not silently replace it with another just because both describe related phenomena.
    def identifiers(r):
        return set(re.findall(r"\b[A-Z0-9]{3,8}\b",r['issuer']))
    codes=set(re.findall(r"\b[A-Z0-9]{3,8}\b",text.upper()))&set.union(*(identifiers(d)for d in book))
    if codes:
        keep&=np.array([bool(identifiers(d)&codes)for d in book])
    ids=np.flatnonzero(keep)
    matches=ids[np.argsort(-ranks[ids],kind='stable')[:TOP]]
    if not len(matches):return r
    return r|dict(index=int(matches[0]),matched=matches.tolist(),scores=ranks[matches].tolist(),
                  cosine=sim[matches].tolist(),overlap=lexical[matches].tolist())


def index(phase):
    lock=embeddings(phase)
    assert read(lock)['spec']['training']==cfg(phase)
    f=located(phase)
    params=dict(spec=cfg(phase),vectors=sha(lock),source=sha(manuscripts(phase,PHRASE)))
    if f.exists():
        d=read(f)
        for k,v in params.items():assert d[k]==v
        return
    tic=monotonic()
    with storage():vectors=vi.check_vectors(items(phase),lock)
    tables={};entries={t:{}for t in TASKS};generic={}
    for t in TASKS:
        if t not in informative():continue
        book=cards(t)
        head=[report(r)for r in book]
        titles=[words(v)for v in head]
        fields=[words(v['field'])for v in book]
        vec=np.stack([vectors[signature(vectorize(x))]for x in head])
        tables[t]=(book,titles,fields,vec,vectors)
        generic[t]=[resolve(plain(t,c),'search',*tables[t])for c in range(len(SPEC[t]['classes']))]
    stats=Counter()
    for t,c,role,mode,pair in walk(phase):
        k=ref(c,role)
        outcome={}
        for typ,(status,text)in pair.items():
            v=resolve(text,status,*tables[t])
            outcome[typ]=v
            stats[status if status!='search'else 'resolved'if v['index']>=0 else 'not found']+=1
        entries[t].setdefault(k,{})[mode]=outcome
    print(phase,dict(stats),flush=True)
    publish(f,params|dict(entries=entries,plain=generic,stats=dict(stats),utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def routes(phase):
    d=read(located(phase))
    assert d['spec']==cfg(phase)and d['vectors']==sha(embeddings(phase))
    return d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=EFFECTS);p.add_argument('step',choices=('embed','resolve'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='embed':embed(a.phase,a.physical)
    else:index(a.phase)

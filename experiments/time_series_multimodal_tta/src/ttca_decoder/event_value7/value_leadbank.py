"""Search the collection an archive provider could describe before any clock-specific lookup."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_vicinity import (INDEX,ROOM,load as extensions,RULES,ORIGINAL,OLDER as BUFFER,
   NAME as METAR,TFX)
from value_outreach import FILE,CASES,PLAN,plans_ as enquiries,VERSUS
from value_pagefit import (reading as existing,mark as fitted,block,rolling,old_state,before,
    HORIZONS,TRACK,CLIP as CLAMP)
from value_pageledger import revised,score,LOG
from value_sensors import merge
import value_vicinity,value_pagefit,value_pageledger,value_outreach
import value_sensors
from value_data import fixed
from collections import OrderedDict
from hashlib import sha256
import re
from value_vicinity_read import extra,full,dossier
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_voices import signature,words
from value_outreach import POINTS
import value_vicinity_read,value_precursor,value_voices

ROOT=PLAN/'on_demand'
TAG='ex_ante_outlets'
EMBED=META/(TAG+'.json')
LIST=ROOT/'matches.json'
QUESTIONS=('topic','contrast',*VERSUS)
TAKE=3
LIMIT=24


def join(parts):return ' '.join(' '.join(str(p).split())for p in parts)


@lru_cache(7)
def menu(t):
    old=existing(t,TRAIN)[0]
    fresh=extensions(t)[0]if t in informative()else []
    return old+fresh


def descriptive(r):
    # Descriptors are static. Never insert the value, frequency today or the current release title.
    terms=r['terms']
    return join((r['title'],r['issuer'],r['topic'],r['axis'],' '.join(terms[:LIMIT])))


@lru_cache(7)
def queries(t):
    plan=enquiries()
    collection=read(CASES)['history'][t]
    result=[]
    for pos,decision in enumerate(collection):
        head=SPEC[t]['question']
        alt=head+' '+decision['origin']+' or '+decision['other']
        for version in QUESTIONS:
            for role in POINTS:
                if version==QUESTIONS[0]:action,q='search',head
                elif version==QUESTIONS[1]:action,q='search',alt
                else:action,q=plan[t][str(pos)][version+'_'+role]
                result.append(dict(prior=decision['source'],side=decision['destination'],proposal=pos,
                     variant=version,intent=role,action=action,text=q))
    return result


def texts():
    for t in TASKS:
        for r in menu(t):yield vectorize(descriptive(r))
        for q in queries(t):
            if q['action']=='search':yield vectorize(q['text'])


def params():
    return dict(program=sha(Path(__file__)),index=sha(INDEX),questions=sha(FILE),lessons=sha(CASES),
       source=sha(fitted(TRAIN)),model=vi.EMB.name,seed=SEED,seeds=list(SEEDS),
       dependencies=[sha(Path(m.__file__))for m in (value_outreach,value_vicinity_read,value_voices,value_precursor)])


def order(dense,lex,rows,limit=TAKE):
    # Reciprocal rank addition. A no-overlap query cannot award terms by catalogue order.
    x=np.argsort(-dense,kind='stable');y=np.argsort(-lex,kind='stable')
    n=len(x)
    scores=1./(1.+np.argsort(x))+np.where(lex>0.,1./(1.+np.argsort(y)),0.)
    ranked=np.argsort(-scores,kind='stable')
    chosen=[]
    for j in ranked:
        if rows[j]['issuer']in [r['issuer']for r in chosen]:continue
        chosen.append(dict(index=int(j),issuer=rows[j]['issuer'],title=rows[j]['title'],
               axis=rows[j]['axis'],cosine=float(dense[j]),terms=float(lex[j]),joint=float(scores[j]),
               cost=rows[j]['expense'],topic=rows[j]['topic']))
        if len(chosen)>=limit:break
    return chosen


def match(t,vec):
    items=menu(t)
    if not items:return []
    names=[descriptive(x)for x in items]
    mat=np.stack([vec[signature(vectorize(x))]for x in names])
    coverage=[words(x)for x in names]
    total=Counter(x for doc in coverage for x in doc)
    idf={k:float(np.log((len(items)+1.)/(.5+v)))for k,v in total.items()}
    out=[]
    for q in queries(t):
        if q['action']=='search':
            y=vec[signature(vectorize(q['text']))]
            text=words(q['text'])
            lex=np.array([sum(idf[w]for w in sorted(text&v))/np.sqrt(len(v)+1.)for v in coverage])
            ranked=order(mat@y,lex,items)
        else:ranked=[]
        out.append(q|dict(matches=ranked))
    return out


def content():
    assert read(EMBED)['spec']['training']==params()
    return dict(params=params(),embed=sha(EMBED))


def run():
    tic=monotonic();spec=content()
    if LIST.exists():
        assert read(LIST)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    with closing(sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True))as db:
        v=Vectors(db)
        tasks={t:match(t,v)for t in TASKS}
    a=[]
    for t,items in tasks.items():
        for q in items:
            for j,m in enumerate(q['matches']):
                a.append(dict(task=t,**{k:y for k,y in q.items()if k!='matches'},rank=j+1,**m))
        print(t,len(items),dict(Counter(q['matches'][0]['topic']for q in items if q['matches'])))
    publish(LIST,dict(spec=spec,results=tasks,table=table(LIST.with_suffix('.csv'),a),
          utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def resolved():
    u=read(LIST)
    assert u['spec']==content()and u['table']==sha(LIST.with_suffix('.csv'))
    return u['results']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('embed','match'));p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    if args.step=='match':run()
    elif args.physical is None:print(utc(),len(set(texts())))
    else:
        # ustc RTX 3090 physical 0 or 1 only; launcher maps to CUDA 2 or 3. vi.ingest re-checks card before load.
        with storage():vi.ingest(TAG,texts(),args.physical,params())

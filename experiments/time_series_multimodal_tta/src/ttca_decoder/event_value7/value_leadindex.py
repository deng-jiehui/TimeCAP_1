"""Evaluate a free phrase without letting either writer touch the forecast-day content or labels."""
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
from value_leadbank import ROOT,LIST,menu,descriptive,resolved,QUESTIONS,TAKE
from value_reportcheck import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,
    write,request,w,VETO,FINISH,clean,MODEL_CACHE,opinion)
import value_relay,value_reportcheck,value_leadbank
from value_leadjudge import BODY as JUDGED,verdict,EXACT,RELATED,ANY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin as reference
from value_purchases import weights,ENOUGH
from value_pagebid import credits,worth,deliver,SCORE,SKILL,VERSIONS
import value_leadjudge,value_pagebid,value_purchases,value_firmness
from value_leadpolicy import (history_ as lessons,MARK as PAYMENT,NEW,OLD,GAP,BLANK,QUOTE,
    TRIAL as PRIOR_TRIAL,estimate as automated,candidate as place,perform as automatic_return,AUTO)
from value_recipe import verify as decode
from value_leadbank import order as rank
from itertools import permutations
import value_leadpolicy
from value_leadcourse import (STUDY,PATH,THEMES,WORDS,split,plan,pools,suggestions,MODES,BASIC,
    CONTROL,LEARN,FALSE,PHRASING,SECTIONS,name_item)
import value_leadcourse

TAG='reformulated_publications'
MARK=META/(TAG+'.json')
PROOF=PATH/'requests.json'
PAIR='baseline'
PREFIX='statistic'
OTHER='perturbed'
BUDGET=3
ID=re.compile(r'\b(?=[A-Z0-9]*[A-Z])(?:K[A-Z0-9]{3}|[A-Z]{6})\b')
WINDOW=re.compile(r'\b(\d+)[\s-]*(?:mins?|minutes?)\b',re.I)


@lru_cache(7)
def applications(t):
    answers={k:suggestions(k)[t]for k in PHRASING}
    out=[]
    for j,r in enumerate(plan()[t]):
        for a,b in product(MODES,SECTIONS):
            key=a+'_'+b
            initial=answers[PHRASING[0]][str(j)][key]
            later=answers[PHRASING[1]].get(str(j),{}).get(key)
            assert bool(later)==(initial[0]=='search')
            for kind,x in zip(PHRASING,(initial,later),strict=True):
                if x is None:x=('skipped','')
                out.append(dict(lesson=j,origin=r['leading'],other=r['other'],group=a,issue=b,
                     version=kind,status=x[0],text=x[1]))
        # Deterministic interventions with identical earlier statistics. Do not read a future outcome.
        order=sorted(r['pool'],key=lambda q:-q['rank'])
        for k,v in enumerate(order[:len(SECTIONS)]):
            card=menu(t)[v['index']]
            for g,q in ((PAIR,SPEC[t]['question']+' '+SPEC[t]['classes'][r['other']]),
                       (PREFIX,name_item(card)),(OTHER,name_item(menu(t)[order[-k-1]['index']]))):
                out.append(dict(lesson=j,origin=r['leading'],other=r['other'],group=g,
                         issue=SECTIONS[k],version=PHRASING[0],status='search',text=q))
    return out


def texts():
    for t in TASKS:
        for row in menu(t):yield vectorize(descriptive(row))
        for v in applications(t):
            if v['status']=='search':yield vectorize(v['text'])


def settings():
    return dict(program=sha(Path(__file__)),early=sha(STUDY),topics=sha(THEMES),wording=sha(WORDS),
       previous=sha(LIST),model=vi.EMB.name,seed=SEED,seeds=list(SEEDS),
       helpers=[sha(Path(m.__file__))for m in (value_leadcourse,value_leadbank,value_precursor)])


def literal(q,names,codes,intervals):
    # Exact constraints on named identifiers and scales, even when a different issue is closer in cosine.
    tokens=set(ID.findall(q))
    active={c for c in tokens if c in codes}
    times=set(WINDOW.findall(q))
    specified=times&intervals
    eligible=np.ones(len(names),bool)
    if active:eligible&=np.array([all(k in n for k in active)for n in names])
    if specified:eligible&=np.array([bool(set(WINDOW.findall(n))&specified)for n in names])
    if 'site:'in q.lower():eligible[:]=False
    return eligible


def score_query(text,names,wgt,common,matrix,content,vec):
    tags,tags_known,intervals=content
    lexical=words(text)
    allowed=literal(text,names,tags_known,intervals)
    identifiers=set(ID.findall(text))
    cos=matrix@vec[signature(vectorize(text))]
    exact=np.array([sum(wgt[k]for k in sorted(lexical&v))/np.sqrt(1.+len(v))for v in tags])
    if not allowed.any():return []
    idx=np.flatnonzero(allowed)
    found=rank(cos[idx],exact[idx],[common[j]for j in idx],BUDGET)
    for rec in found:
        j=int(idx[rec['index']]);rec['index']=j
        rec['matches']=sorted(lexical&tags[j])
        rec['identifiers']=sorted(identifiers&set(ID.findall(names[j])))
    return found


def resolve(t,vec):
    rows=menu(t)
    if not rows:return []
    names=[descriptive(row)for row in rows]
    mat=np.stack([vec[signature(vectorize(txt))]for txt in names])
    tokens=[words(n)for n in names]
    hits=Counter(k for h in tokens for k in h)
    weight={k:float(np.log((len(tokens)+1.)/(.5+v)))for k,v in hits.items()}
    joined=' '.join(names)
    content=tokens,set(ID.findall(joined)),set(WINDOW.findall(joined))
    out=[]
    for q in applications(t):
        items=score_query(q['text'],names,weight,rows,mat,content,vec)if q['status']=='search'else []
        out.append(q|dict(found=items))
    return out


def cfg():
    assert read(MARK)['spec']['training']==settings()
    return dict(inputs=settings(),embedding=sha(MARK))


def run():
    tic=monotonic();spec=cfg()
    if PROOF.exists():
        assert read(PROOF)['spec']==spec
        return
    assert not(OUT/'frozen.json').exists()
    with closing(sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True))as db:
        vec=Vectors(db)
        tasks={t:resolve(t,vec)for t in TASKS}
    rows=[]
    for t,entries in tasks.items():
        for q in entries:
            item=q['found'][0]if q['found']else {}
            rows.append(dict(task=t,**{k:v for k,v in q.items()if k!='found'},hits=len(q['found']),
                 top=item.get('index',-1),title=item.get('title',''),issuer=item.get('issuer','')))
        print(utc(),t,dict(Counter(q['status']for q in entries)))
    publish(PROOF,dict(spec=spec,entries=tasks,sheet=table(PROOF.with_suffix('.csv'),rows),
            seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def lookup():
    q=read(PROOF)
    assert q['spec']==cfg()and q['sheet']==sha(PROOF.with_suffix('.csv'))
    return q['entries']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('action',choices=('embed','match'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='match':run()
    elif a.physical is None:print(utc(),len(set(texts())))
    else:
        # RTX 3090 only: ustc GPU 0/1 are mapped to logical 2/3 by the launcher and verified at load.
        with storage():vi.ingest(TAG,texts(),a.physical,settings())

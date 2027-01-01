"""Evolve topics on earlier installments, separate the wordsmith, then allow later installments to abstain."""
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

PATH=ROOT/'refresh'
STUDY=PATH/'tuition.json'
THEMES=PATH/'questions.json'
WORDS=PATH/'search_terms.json'
PART=2
CONTROL='catalog'
LEARN='feedback'
FALSE='wrong_link'
BASIC='no_context'
MODES=(BASIC,CONTROL,LEARN,FALSE)
SECTIONS=('topic','counter')
PHRASING=('raw','rewrite')
COUNT=6
INCORRECT=2
TEMP=0.
UNIT_COST=1.
READOUT=('benefit','likelihood','wins','versions','replacements','alternative','defend')


def split(z,end):
    n=len(end);j=n//PART
    pos=np.arange(n)
    start=int(z['times'][j])
    old=pos[end<start]
    future=pos[z['times'][:n]>=start]
    assert len(future)and len(old)>0 and old.max()<future.min()
    assert max(end[old])<min(z['times'][future])
    return old,future


def summarize(t,lo,hi):
    ledger=lessons(t);z=state(t,TRAIN)
    hist,held=split(z,ledger['end'])
    ids=ledger['ix'][hist]
    np.testing.assert_equal(hist,ids)
    y=training(t)[z['ix'][ids]]
    p=ledger['prob'][hist]
    old=vote(z['pred'][:,ids],p.shape[-1])
    active=old==lo
    contrast=(y==hi)&active
    defend=(y==lo)&active
    probability=p[:,lo]+p[:,hi]
    ratio=p[:,hi]/np.maximum(probability,EPSILON)
    direction=ledger['change'][hist,:,hi]-ledger['change'][hist,:,lo]
    # Pay a version once in this chronological prefix, even for a repeated publication.
    weight=credits(ledger['answers'][hist],ledger['seen'][hist],VERSIONS)
    ratio_=np.divide(weight,ledger['credit'][hist],out=np.zeros_like(weight),where=weight>0)
    # All traces use the same earlier disclosure, but the normalized rewards are recomputed per prefix.
    g={k:ledger[NEW+'_'+k][hist]*ratio_ for k in QUOTE}
    past=ledger[OLD+'_brier'][hist]*ratio_
    net=g['net'].sum(0);benefit=g['brier'].sum(0)
    # A cheap screening statistic for possible questions, not an evaluation result.
    trail=(direction*(weight*((y==hi).astype(float)-ratio)[:,None])*probability[:,None])
    corr=trail.sum(0)/(1.+np.sqrt((trail*trail).sum(0)))
    strength=benefit/(1.+np.sqrt((g['brier']**2).sum(0)))
    stability=(benefit-past.sum(0))/(1.+np.sqrt(((g['brier']-past)**2).sum(0)))
    quality=corr+strength+stability+net/(1.+np.sqrt((g['net']**2).sum(0)))
    enough=weight.sum(0)>=ENOUGH-EPSILON
    def avg(which):
        u=which[:,None]*weight
        return (u*direction).sum(0)/(1.+u.sum(0))
    good=avg(contrast);bad=avg(defend)
    order=np.argsort(-quality,kind='stable')
    meta=menu(t);seen=set();pool=[]
    # Declare successes AND failures. A candidate may be rejected by either subsequent decision.
    for seq,number in ((order,COUNT),(order[::-1],INCORRECT)):
        used=0
        for k in seq:
            kind=meta[k]['issuer']
            if kind in seen or not enough[k]:continue
            a=dict(index=int(k),rank=float(quality[k]),cost=int(meta[k]['expense']),
                   benefit=float(benefit[k]),likelihood=float(g['logloss'][:,k].sum()),wins=float(net[k]),
                   versions=int(round(weight[:,k].sum())),replacements=float(past[:,k].sum()),
                   alternative=float(good[k]),defend=float(bad[k]))
            pool.append(a);seen.add(kind);used+=1
            if used>=number:break
    assert len(pool)>=2
    return dict(leading=lo,other=hi,rows=len(hist),predicted=int(active.sum()),mistaken=int(contrast.sum()),
      right=int(defend.sum()),end=int(ledger['end'][hist].max()),next=int(z['times'][held].min()),
      count=len(held),pool=sorted(pool,key=lambda x:digest([SEED,t,lo,hi,x['index']])))


def setting():
    return dict(code=sha(Path(__file__)),feed=sha(PAYMENT),tape=sha(dossier(TRAIN)),early=sha(fitted(TRAIN)),
             start=sha(records(TRAIN)),basis=sha(STAMP),seed=SEED,seeds=list(SEEDS),
             support=ENOUGH,top=COUNT,bottom=INCORRECT,split=PART,
             sources=[sha(Path(m.__file__))for m in (value_leadpolicy,value_leadbank,value_assimilate)])


def build():
    now=monotonic();cfg=setting()
    if STUDY.exists():
        assert read(STUDY)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    rows={}
    for t in TASKS:
        m=len(SPEC[t]['classes'])
        rows[t]=[summarize(t,i,j)for i,j in permutations(range(m),2)]if t in informative()else []
        print(utc(),t,len(rows[t]),[(r['rows'],r['count'])for r in rows[t][:1]],flush=True)
    publish(STUDY,dict(spec=cfg,rows=rows,utc=utc(),seconds=monotonic()-now))


@lru_cache(1)
def plan():
    q=read(STUDY);assert q['spec']==setting()
    return q['rows']


def name_item(d):
    return clean(' / '.join(dict.fromkeys((d['issuer'],d['title'],d['axis']))))[:145]


def numbers(row):
    k={name:format(row[name],'+.2f')for name in READOUT}
    return (' n='+str(row['versions'])+' gain='+k['benefit']+' old='+k['replacements']+
       ' net='+k['wins']+' missed='+k['alternative']+' right='+k['defend'])


def lesson(t,brief,mode):
    if mode==BASIC:return ''
    stats=mode in (FALSE,LEARN)
    pool=brief['pool']
    offset=0 if mode!=FALSE else len(pool)//2
    values=[]
    for j,v in enumerate(pool):
        info=numbers(pool[(j+offset)%len(pool)])if stats else ''
        values.append(name_item(menu(t)[v['index']])+info)
    paragraph='Here are examples of what could be observed at the forecast cutoff. '
    if stats:
        paragraph+=('Earlier resolved examples: this forecast was made '+str(brief['predicted'])+' times. '
            'It was right '+str(brief['right'])+' times and missed the alternative '+str(brief['mistaken'])+
            ' times. For each source, n is distinct records, gain is reduction in probability loss (higher is '
            'better), old is gain from obsolete data, net is fixes minus harms. Missed and right give the '
            'typical support for the alternative when it actually happened versus when the first forecast '
            'was right. Favor a positive gain over old and a mechanism that makes physical or economic sense. '
            'Avoid spurious evidence and harm.')
    return paragraph+'\n'+'\n'.join(values)


def describe(t,d):
    labels=SPEC[t]['classes']
    return ('Forecast: '+SPEC[t]['question']+'\nBackground: '+', '.join(fixed(t))+
         '.\nThe current forecast is "'+labels[d['leading']]+'". The alternative is "'+labels[d['other']]+'".')


def subject(t,d,mode,role):
    motive=('What specific signal would detect this overlooked alternative in time?'if role==SECTIONS[0]else
           'What independent observable would tell us to keep the current forecast when it is right?')
    return '\n'.join(x for x in (describe(t,d),lesson(t,d,mode),motive,
        'Specify ONE short research topic with the observable, location or instrument, and the time window. '
        'You may propose other sources. Avoid a forecast, statistics, actual observations, explanations '
        'and numbered answers. Use 5-18 English words. If none is credible, return only STOP.')if x)


def polish(t,d,phrase):
    return '\n'.join((describe(t,d),'Research topic: '+clean(phrase),
          'Form one concise search phrase using the concrete identifiers or vocabulary of the original '
          'publisher. Preserve the subject, quantity and horizon. No invented observation, explanations, '
          'URLs or dates. Return only the search phrase in English. Return STOP if not feasible.'))


def pools():
    for t,d in plan().items():
        for j,r in enumerate(d):
            for mode,role in product(MODES,SECTIONS):
                yield t,j,r,mode,role,mode+'_'+role


@lru_cache(2)
def jobs(stage):
    assert stage in PHRASING
    work={t:defaultdict(dict)for t in TASKS}
    for t,j,d,mode,role,k in pools():
        if stage==PHRASING[0]:q=subject(t,d,mode,role)
        else:
            action,topic=suggestions(PHRASING[0])[t][str(j)][k]
            if action!='search':continue
            q=polish(t,d,topic)
        work[t][str(j)][k]=q
    return {k:dict(v)for k,v in work.items()}


def file(stage):return THEMES if stage==PHRASING[0]else WORDS


def cfg(stage):
    return dict(program=sha(Path(__file__)),phase=stage,lessons=sha(STUDY),
        prior=sha(THEMES)if stage==PHRASING[1]else '',model=REVISION,system=digest(SYSTEM),seed=SEED,
        seeds=list(SEEDS),temperature=TEMP,top_p=1.,tokens=LIMIT,driver=sha(Path(value_relay.__file__)))


@lru_cache(2)
def suggestions(stage):
    raw=decode(file(stage),jobs(stage),cfg(stage))
    return {t:{j:{k:w.decode(v)for k,v in variants.items()}for j,variants in rows.items()}for t,rows in raw.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHRASING);p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage==PHRASING[0]:build()
    total=len(request(jobs(a.stage))[0])
    print(utc(),total,'distinct requests',flush=True)
    if a.physical is not None:
        write(file(a.stage),cfg(a.stage),jobs(a.stage),a.physical)
        print(utc(),Counter(k for v in suggestions(a.stage).values()for r in v.values()for k,q in r.values()))

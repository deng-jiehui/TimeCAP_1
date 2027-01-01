"""Ask for a falsifiable mechanism, then rewrite it into an archive search. Neither is a data value.

No labels from the comparison segment are fed to either writer. The update sees its own earlier
retrieval and retrospective payoff, including zero for each unsuccessful search.
"""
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

BRAIN=HOME/'proposals'
THEME='topic'
PHRASE='phrase'
INK=(THEME,PHRASE)
SELF='learn'
BLIND='blind'
NOISE='placebo'
STYLES=(SELF,BLIND,NOISE)
SUPPORT='explain'
RIVAL='challenge'
SLOTS=(SUPPORT,RIVAL)
DISPLAY=2
CLIP=123
BANK=BRAIN/PHASE1/'retrieved.json'


def questions(t):
    if t not in informative():return ()
    return [(c,role)for c in range(len(SPEC[t]['classes']))for role in SLOTS]


def ref(c,role):return str(c)+'_'+role


def context(t,c):
    return ('Prediction: '+SPEC[t]['question']+' Event under examination: '+SPEC[t]['classes'][c]+'. Existing information: '+
            ', '.join(fixed(t))+'. A query is made before the event; only earlier releases and forecasts count.')


@lru_cache(48)
def importance(t,phase,style):
    h=history_(t)
    signal=h[phase].copy()
    if style==NOISE:
        # Permute attribution, preserving the marginal distribution and menu.
        rng=np.random.default_rng(int(digest([SEED,t,phase])[:12],16))
        signal=signal[rng.permutation(len(signal))]
    if style==BLIND:signal[:]=0.
    return signal


@lru_cache(224)
def menu(t,c,phase,style):
    d,ordinal=desk(t)
    signal=importance(t,phase,style)[:,c]
    x=d['value'][prior(t)['ix'][before(t,phase)]]
    ok=np.isfinite(x).sum(0)>=MIN
    usable=np.sum(np.isfinite(x)&(x!=0.),axis=0)
    out=[]
    for j,r in enumerate(ordinal):
        avail=np.flatnonzero(ok&(d['offer']==j))
        if not len(avail):continue
        order=np.argsort(-(usable[avail]if style==BLIND else np.abs(signal[avail])),kind='stable')
        def label(i):
            tag=cards(t)[i]['field']
            return tag if style==BLIND else tag+f' ({signal[i]:+.1f})'
        tags=[label(i)for i in avail[order[:DISPLAY]]]
        out.append(heading(r)+' | '+', '.join(tags))
    return '\n'.join(out)


def summary(t,c,phase,style):
    if style==BLIND:return 'No feedback on historical results is given.'
    h,y=training_data(t);ix=before(t,phase)
    q=h['p'][:,ix,c].mean(0)
    truth=y[ix]==c
    old=(h['pred'][:,ix]==c).sum(0)>=2
    return (f'Past cases: {len(ix)}. Event observed {truth.sum()}, expected {q.sum():.1f}. '
           f'Missed {sum(truth&~old)}, false alarms {sum(old&~truth)}. '
           'Historical event residual association after allowing for prior predictions: + often missed when high, '
           '- less common when high. These are noisy, not proof. Reject irrelevant coincidences.')


def cite(t,j):
    if j<0:return 'unresolved'
    d=cards(t)[j]
    return d['issuer']+' '+d['field']


@lru_cache(1)
def previous_():
    f=read(BANK)
    assert f['source']==sha(dest(PHASE1,PHRASE))
    return f['entries']


def reference(t,c,role,style):
    ok=before(t,PHASE2)
    a=period(t)[1]
    i=np.intersect1d(a,ok)
    h=history_(t)
    assert h['use'][i].all()and h['end'][i].max()<h['cut'][period(t)[2][0]]
    items=previous_()[t][ref(c,role)][style]
    out=['Previous attempt. Every failure to find applicable data earned zero.']
    for k in INK:
        q=items[k]
        j=q['index']
        entry=k+': '+(q['text'][:CLIP]if q['status']=='search'else q['status'])+' -> '+cite(t,j)+'.'
        if j>=0 and style!=BLIND:
            w=j if style!=NOISE else (j+len(cards(t))//2)%len(cards(t))
            hits=int(h['active'][i,w].sum())
            g=h['brier'][i,w].sum()
            f=h['net'][i,w].sum()
            entry+=' '+str(hits)+' usable responses in '+str(len(i))+f' attempts, total Brier gain {g:+.3f}, net correct {f:+.1f}.'
        out.append(entry)
    return '\n'.join(out)


def idea(t,c,role,style,phase):
    objective=('Find a leading observation that could expose a missed event.'if role==SUPPORT else
       'Find evidence that could contradict a false alarm through a different physical or economic mechanism.')
    return '\n'.join(r for r in (context(t,c),objective,summary(t,c,phase,style),
        'Illustrative archive topics, not restrictions:',menu(t,c,phase,style),
        reference(t,c,role,style)if phase==PHASE2 else '',
        'Write one concise testable hypothesis. Name one issuer or instrument, its measurement, and why it '
        'increases or reduces the chance of the event. You may propose any other search, keep a useful topic '
        'or drop a useless one. Do not state current values. Return one line, 10-23 English words, or STOP.')if r)


def query(t,c,claim):
    return '\n'.join((context(t,c),'Hypothesis to investigate: '+claim,
           'Write one compact search string for the actual record and relevant measurement. Use the exact '
           'issuer, entity or ticker, field and observation period if known. Preserve the topic. Omit the '
           'rationale, outcome, punctuation and dates. Only 4-14 English words. Return STOP if infeasible.'))


def dest(phase,kind):return BRAIN/phase/(kind+'.json')


@lru_cache(4)
def jobs(phase,kind):
    assert phase in EFFECTS and kind in INK
    work={}
    for t in TASKS:
        rows={}
        for c,role in questions(t):
            group=ref(c,role);line={}
            for style in STYLES:
                if kind==THEME:
                    text=idea(t,c,role,style,phase)
                else:
                    act,q=answers(phase,THEME)[t][group][style]
                    if act!='search':continue
                    text=query(t,c,q)
                line[style]=text
            rows[group]=line
        work[t]=rows
    return work


def cfg(phase,kind):
    return dict(program=sha(Path(__file__)),phase=phase,part=kind,earlier=sha(mature()),
        earlier_ideas=sha(BANK)if phase==PHASE2 else '',proposals=sha(dest(phase,THEME))if kind==PHRASE else '',
        seed=SEED,seeds=list(SEEDS),model=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,tokens=LIMIT,
        software=[sha(Path(m.__file__))for m in (value_regionalfit,value_seek,value_recipe,w)])


@lru_cache(4)
def answers(phase,kind):
    d=verify(dest(phase,kind),jobs(phase,kind),cfg(phase,kind))
    return {t:{k:{m:w.decode(q)for m,q in row.items()}for k,row in a.items()}for t,a in d.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=EFFECTS);p.add_argument('kind',choices=INK)
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    proposals=jobs(a.phase,a.kind)
    jobs_,_=request(proposals)
    print(utc(),len(jobs_),'requests, maximum characters',max(len(x[0])for x in jobs_.values()),flush=True)
    if a.physical is not None:
        write(dest(a.phase,a.kind),cfg(a.phase,a.kind),proposals,a.physical)
        d=answers(a.phase,a.kind)
        print(utc(),dict(Counter(v[0]for m in d.values()for r in m.values()for v in r.values())))

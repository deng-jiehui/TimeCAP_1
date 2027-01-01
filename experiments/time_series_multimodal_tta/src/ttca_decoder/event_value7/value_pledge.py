"""Use an actual failed search and settled, signed decision gains to draft a new question at each origin."""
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
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,AXES,SMOOTH,EPS,CAP,MEAN,
             MARGINAL,MINIMUM,matrix,partitions,proportions,move,load,mark as indexed,signal,inventory)
from value_assimilate import limit
from value_repoll import INCUMBENTS,benchmark
from value_check import brier
from scipy.special import expit,logit,softmax,ndtr
from value_backcast import delivery,moved
import value_partition,value_repoll
from value_crossings import (HOME,EARLIER,SECOND,HOLDOUT,WEIGHT,DIAGONAL,SUPPORT,
          RANK,GAP,WEAK,WAVE,TYPES,CLIP,BATCH,FLOOR,seal,open_,receipts,orientation,fit_,moves)
from value_scout import (setup as scenario,write,w,REVISION,SYSTEM,LIMIT,request,verify)
from value_outline import (combined,parse,title)
from value_readbid import note as earlier_feedback
from value_finder import reports as earlier_reports
from value_conditions import value
import value_crossings,value_scout,value_outline,value_readbid,re,csv

ROOT=HOME/'live'
LEARNED='trained'
CONTROL='untrained'
SHUFFLE='displaced'
WRITERS=(LEARNED,CONTROL,SHUFFLE)
ACTIVE=GAP
INDEX=9
DIM=4
WIDTH=320
TOLL=.5
EVIDENCE=('decisions','probability','baseline','relative','first','all')
BASE=EVIDENCE[0]
SUMMARY='body'
SIZE=5
PROMPT=('Choose a complementary fact to check now. The names below are examples from *old* publications, '
        'not current search results or a fixed menu. You may propose another topic or decline. '
        'Prefer plausible mechanisms to incidental correlations. If a market or city name is not the '
        'published object, specify the actual location, agency, or proxy code to be looked up. '
        'Prior success is a clue and not a guarantee. Do not supply a prediction.\n'
        'Write a precise issuer or topic, a semicolon, then concise literal keywords for the quantity, '
        'time span or event to verify. Separate the two parts with ; only, never a pipe. '
        'Specify only one lookup. No prose, dates or explanation. '
        'Return STOP if looking up such evidence is unwarranted.')


@lru_cache(72)
def memory(t,method=ACTIVE):
    x=open_(t,EARLIER)
    return {key[len(method)+1:]:val for key,val in x.items()if key.startswith(method+'_')}


@lru_cache(256)
def earned(t,method=ACTIVE,metric=BASE):
    x=memory(t,method)
    amount=x['gain']/(TOLL+x['gain_sd'])
    saved=x['correct']-x['harm']
    prob=np.maximum(x['strength'],0.)
    cap=np.maximum(x['amount'],0.)
    valid=(x['gain']>0.)&(x['gain']>x['prior'])&(prob>0.)&(cap>0.)
    hard=np.maximum(saved,0.)/np.sqrt(1.+x['correct']+x['harm'])
    if metric==BASE:r=amount*hard*prob
    elif metric=='probability':r=amount*prob
    elif metric=='baseline':r=amount*hard*prob;valid=(x['gain']>0.)&(cap>0.)
    elif metric=='relative':r=(x['gain']-x['prior'])*hard
    elif metric=='first':return prob
    elif metric=='all':return np.ones_like(prob)
    else:raise KeyError(metric)
    return np.where(valid,r,0.)


@lru_cache(14)
def opportunities(t,s,prior='routine'):
    z=benchmark(t,s,prior)
    pressure=[];modes=[]
    for j in range(len(matrix(z['p'].shape[-1]))):
        up=value(z,j,CLIP)
        down=value(z,j,-CLIP)
        pressure.append(np.maximum(up,down))
        modes.append(np.where(up>down,1,-1))
    return np.stack(pressure,1),np.stack(modes,1)


@lru_cache(7)
def old(t):
    rows=earlier_reports(t,EARLIER)
    data_=read(earlier_feedback(SECOND,SUMMARY))
    path=earlier_feedback(SECOND,SUMMARY).with_suffix('.csv')
    assert sha(path)==data_['summary']
    with path.open()as fd:
        r=next(d for d in csv.DictReader(fd)if d['task']==t and d['query']=='direct')
    examples=Counter()
    for x in rows:
        rec=x['requests']['direct']['receipt']
        if rec:examples[x['docs'][rec]['issuer']]+=1
    _,issuer,terms=rows[-1]['requests']['direct']['lookup']
    top=', '.join(n+' '+str(q)for n,q in examples.most_common(3))
    score=float(r['gain_sum']);correction=float(r['fix'])-float(r['harm'])
    return (f'Earlier request "{issuer} {terms}" retrieved {top or "nothing"}. '
       f'Total loss reduction {score:+.2f}, net corrections {correction:+.1f}. '
       'Avoid repeating a mismatched request.')


@lru_cache(256)
def shortlist(t,a):
    meta,_=load(t,EARLIER)
    prices=earned(t)[:,a]
    fallback=earned(t,ACTIVE,'first')[:,a]
    chosen=[];seen=set()
    for ranking in (prices,fallback):
        for i in np.argsort(-ranking,kind='stable'):
            name=meta[i]['issuer']
            if ranking[i]<=FLOOR or name in seen:continue
            chosen.append(int(i));seen.add(name)
            if len(chosen)>=INDEX:break
        if len(chosen)>=INDEX:break
    return np.random.default_rng(SEED+a).permutation(chosen).astype(int)


def label(row):
    axis=combined(row)
    return row['issuer']+' | '+axis[len(row['issuer']):].lstrip()


@lru_cache(336)
def cards(t,a,v):
    rows,_=load(t,EARLIER);m=memory(t)
    js=shortlist(t,a)
    order=np.roll(js,1)if v==SHUFFLE else js
    lines=[]
    for j,k in zip(js,order):
        line=label(rows[j])
        if v!=CONTROL:
            gain=m['gain'][k,a];saved=m['correct'][k,a]-m['harm'][k,a]
            line+=f' [{gain:+.2f}, {saved:+.1f}]'
        lines.append(line)
    return '\n'.join(lines)


def subject(t,s):
    z=state(t,s);p=z['p'].mean(0)
    mask=matrix(p.shape[1]).sum(1)
    pressure,_=opportunities(t,s)
    pick_=vote(z['pred'],p.shape[1])
    g=np.maximum(0.,pressure)
    # Only compare alternatives that include the standing decision.
    quality=earned(t).max(0)
    allowed=(mask[:,pick_].T>0)&(quality>FLOOR)
    actions=np.where(allowed,g*quality[None],0.)
    return np.where(actions.max(-1)>FLOOR,actions.argmax(-1),-1)


@lru_cache(14)
def draft(t,s):
    assert s in (SECOND,HOLDOUT)
    z=state(t,s);n=len(z['ids'])
    if t not in informative():return np.full(n,-1)
    assert state(t,EARLIER)['end'].max()<z['times'].min()
    return subject(t,s)


def messages(t,s,v):
    plans=draft(t,s)
    if not (plans>=0).any():return {}
    d=data(t);z=state(t,s);p=z['p'].mean(0)
    names=SPEC[t]['classes']
    prior=vote(z['pred'],len(names))
    base='\n'.join(scenario(t))
    feedback=old(t)if v!=CONTROL else ''
    if v==SHUFFLE:feedback=''  # only a displaced suggestion control, not a full training permutation
    out={}
    for i in np.flatnonzero(plans>=0):
        a=int(plans[i])
        left,right=title(t,a)
        probabilities=', '.join(f'{key} {round(100.*amount,1)}%'for key,amount in zip(names,p[i]))
        intro=(f'Current probabilities {probabilities}. Decision {names[prior[i]]}. '
               f'Which information now best distinguishes {left} from {right}?')
        context=w.clean(str(d['summary'][z['ix'][i]]))[:WIDTH]
        trail='Old examples in the form issuer | subject and measurement.'
        if v!=CONTROL:trail+=' Brackets show loss reduction and net corrections on held-forward past cases.'
        text='\n'.join(line for line in (base,intro,'History summary: '+context,feedback,trail,cards(t,a,v),PROMPT)if line)
        out[str(int(i))]={'lookup':text}
    return out


@lru_cache(8)
def jobs(s,v):return {t:messages(t,s,v)for t in TASKS}


def field(s,v):return ROOT/s/(v+'.json')


def settings(s,v):
    return dict(code=sha(Path(__file__)),stage=s,method=v,trained=sha(seal(EARLIER)),
       negative=sha(earlier_feedback(SECOND,SUMMARY)),fit=sha(indexed(EARLIER)),base=sha(records(s)),
       question=sha(Path(value_scout.__file__)),model=REVISION,temperature=0.,top_p=1.,seed=SEED,
       issuance=sha(Path(value_crossings.__file__)),message=digest(PROMPT),system=digest(SYSTEM),
       seeds=list(SEEDS),max_tokens=LIMIT,system_reader=sha(Path(w.__file__)),price=BASE,
       discovery=sha(STAMP),window=WIDTH,size=INDEX,penalty=TOLL)


@lru_cache(12)
def decisions(s,v):
    raw=verify(field(s,v),jobs(s,v),settings(s,v))
    out={}
    for t in TASKS:
        planned=draft(t,s)
        prompts=[]
        for i,a in enumerate(planned):
            one=('declined','','')if a<0 else parse(raw[t][str(i)]['lookup'])
            prompts.append(one)
        out[t]=tuple(prompts)
    return out


def compute(s,v,physical,inspect):
    spec=settings(s,v)
    source=jobs(s,v);work,_=request(source)
    print(utc(),s,v,'cost',len(work),'origins',{k:len(q)for k,q in source.items()},
          'longest',max([0]+[len(q[0])for q in work.values()]))
    if inspect:return
    assert physical is not None
    write(field(s,v),spec,source,physical)
    q=decisions(s,v)
    print(utc(),{t:dict(Counter(a for a,b,c in q[t]))for t in TASKS})


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(SECOND,HOLDOUT));p.add_argument('version',choices=WRITERS)
    p.add_argument('--physical',type=int,choices=(0,1));p.add_argument('--inspect',action='store_true')
    a=p.parse_args();compute(a.stage,a.version,a.physical,a.inspect)

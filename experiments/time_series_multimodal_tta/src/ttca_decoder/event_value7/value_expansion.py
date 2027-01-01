"""A proposal can request a new public series, a dated notice, or a search outside the current tools.

Replies never turn into executable URLs. Only recognized instrument identifiers can spend a typed
archive request. Reuse previously timed publications; an open query without a connector is logged.
"""
from value_entrant import (ROOT,STAMP,informative,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,
       ArgumentParser,monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,
       save_npz,fixed,SPEC,training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,
       moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,
       STATION,ARTICLE,VIEW,MIN,periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,
       re,legacy)
from value_seek import write,request,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_discover import CONNECTIONS
from value_almanac import SERVICE,STAMP as ALMANAC,shelf,response,schedule
from value_tickbook import MARKET,REGULAR,aligned
from value_spine import load as support,stamp as fitted
from value_web import public_words
import value_entrant,value_discover,value_tickbook,value_almanac,value_spine

IDEAS=ROOT/'expansion.json'
NAMES={**{k:v for k,v in MARKET.items()if k not in REGULAR},**CONNECTIONS}
LANES=('unrestricted','calendar','markets','alternative','phrase','notice')
VERSIONS=('blank','context','training')
WEB='Find one missing public fact that could help us decide. Write a concrete web search query naming its most credible source.'
JOIN=', '
MARKET_WORDS='Available cross-market minute archives (quoted proxies, not official closes): '
CLOCK_WORDS='Public plans available before prediction include: '


def facts(t):
    h,z=history(t,'fit');d=support(t,'fit')
    y=h['y'];prior=h['p'].argmax(1);x=d['actual'][h['ix']]
    low=h['p'][np.arange(len(y)),y]<.5
    idx=np.flatnonzero(low)
    common,count=np.unique(x,return_counts=True)
    j=count.argmax();mode=common[j]
    unusual=np.flatnonzero((x==mode)&low)
    summary=[]
    for c,name in enumerate(SPEC[t]['classes']):
        summary.append(f'{name}: {int(np.sum((y==c)&low))} underpredicted')
    notes=['Earlier errors where the realized class had less than half the probability (not a sample of future labels).',
           '; '.join(summary)+'.']
    if count[j]>1 and len(unusual):
        notes.append(f'One EXACT value of the underlying normalized outcome repeated {int(count[j])} of {len(y)} times. '
             f'{len(unusual)} were unexpected including class "{SPEC[t]["classes"][y[unusual[0]]]}". '
             'Consider both real events and publication conditions.')
    if len(idx):
        a,b=Counter((int(prior[i]),int(y[i]))for i in idx).most_common(1)[0][0]
        notes.append('Frequent surprise: expected "'+SPEC[t]['classes'][a]+'", got "'+SPEC[t]['classes'][b]+'".')
    return ' '.join(notes)


def short(t):
    return 'Some existing reports: '+JOIN.join(sorted({r['service']for r in library(t)}))+'.'


def prompt(t,lane,version):
    text=[SPEC[t]['question'],CONTRACT[frequency(t)],'Fixed background: '+JOIN.join(fixed(t))+'.']
    if version!='blank':text.append(short(t))
    if version=='training':text.append(facts(t))
    text.append('Your task is to find additional NEW evidence available before we issue the prediction. '
         'Do not invent current values, dates, outcomes or explanations.')
    if lane=='unrestricted':text.append(WEB)
    elif lane=='calendar':
        text.extend([CLOCK_WORDS+JOIN.join(SERVICE)+'.',
        'Consider announced events that affect how the target will be reported or the size of a future move. '
        'What date or schedule should we verify? Write one exact search for the most useful notice or STOP.'])
    elif lane in ('markets','alternative'):
        if lane=='markets':names=NAMES
        else:names=CONNECTIONS
        text.append(MARKET_WORDS+JOIN.join(k+' '+v for k,v in names.items())+'.')
        goal=('a potential lead or risk-off surprise'if lane=='markets'else
             'a distinct confirmation or contradiction from a new instrument')
        text.append('Search for '+goal+' outside the fixed background. Only when relevant, list up to three '
             'searches about separate instruments. Use the exact symbol followed by a short event query. '
             'Separate searches with semicolons, or STOP.')
    elif lane=='phrase':
        text.append('Find a public primary source that would explicitly distinguish the event in the question '
            'from a misleading proxy. Name source and precise wording to search for, or STOP.')
    elif lane=='notice':
        text.append('Search for a valid and timely public notice indicating an exception, local disruption, '
           'or counterexample where the main forecast is misleading. Give one concrete search or STOP.')
    else:raise ValueError(lane)
    text.append('Give only the query text. If you cannot identify useful information for this specific target, output STOP.')
    return '\n'.join(text)


@lru_cache(1)
def plans():return {t:{lane:{v:prompt(t,lane,v)for v in VERSIONS}for lane in LANES}for t in TASKS}


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),sources=NAMES,calendar=sha(ALMANAC),
      basis=sha(STAMP),training=sha(fitted('fit')),model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT,
      system=digest(SYSTEM),lanes=list(LANES),versions=list(VERSIONS),modules=[
          sha(Path(m.__file__))for m in (value_entrant,value_discover,value_tickbook,value_almanac,value_spine)])


def symbols(raw):
    found=[]
    for k in re.findall(r'(?<![A-Z])([A-Z]{3})/?([A-Z]{3})(?![A-Z])',raw.upper()):
        code=''.join(k)
        if code in NAMES and code not in found:found.append(code)
    return tuple(found[:3])


@lru_cache(1)
def proposals():return verify(IDEAS,plans(),cfg())


def reports():
    for t,x in proposals().items():
        for kind,r in x.items():
            for v,item in r.items():
                text=clean(item)
                stop=text.strip(' .').upper()=='STOP'
                ask=symbols(text)if not stop and kind in ('markets','alternative')else ()
                yield dict(task=t,lane=kind,version=v,query=text,stopped=stop,symbols=' '.join(ask),
                             safe=bool(not stop and public_words(text)),eligible=t in informative())


def log():
    q=IDEAS.with_name('proposals.json');f=q.with_suffix('.csv')
    if q.exists():assert read(q)['input']==sha(IDEAS)and read(q)['log']==sha(f);return
    rows=list(reports())
    publish(q,dict(input=sha(IDEAS),log=table(f,rows),utc=utc()))
    print(utc(),len(rows),'stopped',sum(r['stopped']for r in rows),'series',Counter(
                    v for r in rows for v in r['symbols'].split()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('op',choices=('write','prepare','check'));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.op=='prepare':print(utc(),len(request(plans())[0]))
    elif a.op=='write':
        # Physical RTX 3090 0 or 1 only, remapped to logical 2 or 3 before invoking the verified writer.
        write(IDEAS,cfg(),plans(),a.physical);log()
    else:log()

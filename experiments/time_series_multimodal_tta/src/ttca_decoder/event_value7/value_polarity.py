"""Learn structural sign constraints on prospective event queries, before seeing current readings.

Each issuer adapter supplies a field and its temporal role. Two independent orderings check whether
the same support set is returned. The analyst can decline even if the empirical return looks good.
"""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_casebook import CONTRACT,frequency
from value_seek import write,request,REVISION,SYSTEM,LIMIT
from value_recipe import verify
import value_transit,value_recipe,value_casebook,value_seek,re

HOME=ROOT/'structure'
NOTE=HOME/'annotations.json'
ORDERS=('natural','reverse')
GROUPS={
    LAYER:'Intraday bid movement in an instrument during a recent interval, already known before forecasting. Returns are always backward looking. Cross-asset proxies can be ambiguous.',
    GUIDE:'Local station outlook inside the forecast interval, issued in advance. Liquid, ice and snow fields include precipitation probability. The aggregate precipitation fields do not distinguish type.',
    WITNESS:'Airport observations of the preceding hours near the target, already observed by the decision time.',
    TERM:'Recently published monthly volatility futures. Short and long spreads are distant minus nearest contract, backward means descending curve.',
    WEEKLY:'Published weekly surveillance reports, potentially released late. A change is the difference from an earlier release.',
    PATCH:'Regional thunderstorm forecast, valid for part of the forecast interval. Coverage is over the surrounding area.',
    DRAIN:'An official announcement frequency based on filings disclosed by the cutoff, without the earnings details.',
    BULLETIN:'A new published central bank announcement or its already observed market reaction. An article can be routine.',
    SERIES:'Radar reflectivity near the target before forecasting. A positive radial contraction means the pattern moved inward. Echoes can be non-liquid or spurious.'}
PANEL='ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def grouping(row):
    group=row['group']
    if group==LAYER:return row['title'].split(' during the last')[0]
    if group in (GUIDE,WITNESS,SERIES,PATCH):return group
    if group==WEEKLY:return row['title'].split(' previous')[0]
    return row['title']


def identity(row):return grouping(row),row['text']


@lru_cache(7)
def dictionary(t):
    result_={}
    for row in catalogue(t):
        if row['origin'].startswith('body:')or row['related']:continue
        for text in row['fields']:
            key=grouping(row),text
            result_.setdefault(key,dict(subject=key[0],field=text,group=row['group']))
    return list(result_.values())


def presentation(t,order):
    x=list(enumerate(SPEC[t]['classes']))
    return x if order=='natural'else x[::-1]


def prompt(t,v,order):
    choices=presentation(t,order)
    lines=[SPEC[t]['question'],CONTRACT[frequency(t)],
       'Candidate outcomes: '+'; '.join(PANEL[i]+' '+c for i,(_,c)in enumerate(choices))+'.',
       'What additional observation is worth checking before deciding? Candidate: '+v['subject']+'.',
       GROUPS[v['group']],'Exact measurement: '+v['field']+'.',
       'Identify the direction justified by the MEANING of this measurement, before seeing any data. '
       'Think of a much HIGHER reading than expected, then a much LOWER reading. For each, which outcome '
       'or outcomes does it specifically support? A proxy is not a direct observation. A null reading '
       'need not support the opposite. Use NONE if ambiguous or unrelated. Use multiple letters together '
       'for an identified subset only. No forecasting of actual future information.',
       'Return only two groups of letters separated by a slash: HIGH / LOW. No explanation.']
    return '\n'.join(lines)


@lru_cache(1)
def jobs():
    return {t:{str(j):{v:prompt(t,row,v)for v in ORDERS}for j,row in enumerate(dictionary(t))}for t in TASKS}


def config():
    return dict(code=sha(Path(__file__)),topics=sha(DONE),seed=SEED,seeds=list(SEEDS),
        definitions=GROUPS,model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT,system=digest(SYSTEM),
        orders=list(ORDERS),helpers=[sha(Path(m.__file__))for m in
                                     (value_transit,value_casebook,value_recipe,value_seek)])


def decode(t,order,raw):
    view=presentation(t,order);k=len(view)
    text=clean(raw).upper().replace(' ','').strip('.'+chr(96))
    sides=text.split('/')
    if len(sides)!=2:return None
    outputs=[]
    for x in sides:
        if x in ('NONE','NA','-'):outputs.append([]);continue
        if not re.fullmatch('['+PANEL[:k]+']+',x):return None
        y=sorted(set(view[PANEL.index(c)][0]for c in x))
        if len(y)!=len(x):return None
        outputs.append(y if len(y)!=k else [])
    return outputs


@lru_cache(1)
def responses():return verify(NOTE,jobs(),config())


def pairs(t,j):
    raw=responses()[t][str(j)]
    return [decode(t,v,raw[v])for v in ORDERS]


def combine(decoded,k,how='both'):
    if how=='both'and any(d is None for d in decoded):return np.zeros((2,k))
    forecasts=[]
    for j,row in enumerate(decoded):
        x=np.zeros((2,k))
        if row is not None:
            for a,group in enumerate(row):x[a,group]=1.
        forecasts.append(x)
    if how=='both':out=forecasts[0]*forecasts[1]
    elif how=='any':out=np.mean(forecasts,axis=0)
    else:out=forecasts[ORDERS.index(how)]
    out=np.maximum(out-out[::-1],0.)
    return out-out.mean(1,keepdims=True)


@lru_cache(40)
def signals(t,how):
    k=len(SPEC[t]['classes'])
    return {(v['subject'],v['field']):combine(pairs(t,j),k,how)for j,v in enumerate(dictionary(t))}


def audit():
    f=NOTE.with_suffix('.csv');m=NOTE.with_name('check.json')
    if m.exists():
        assert read(m)['input']==sha(NOTE)and read(m)['file']==sha(f)
        return
    rows=[]
    for t in TASKS:
        for j,item in enumerate(dictionary(t)):
            opinions=pairs(t,j)
            raw=responses()[t][str(j)]
            rows.append(dict(task=t,j=j,**item,**raw,invalid=sum(x is None for x in opinions),
                  identical=opinions[0]is not None and opinions[0]==opinions[1],
                  supported=int(np.any(combine(opinions,len(SPEC[t]['classes']))))))
    publish(m,dict(input=sha(NOTE),file=table(f,rows),utc=utc()))
    print(utc(),len(rows),'invalid',sum(r['invalid']for r in rows),'supported',sum(r['supported']for r in rows))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('op',choices=('prepare','write','audit'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.op=='prepare':print(utc(),len(request(jobs())[0]),'distinct')
    elif a.op=='write':
        # Server mapping physical 0/1 -> CUDA 2/3. The shared writer checks the RTX 3090 and UUID.
        write(NOTE,config(),jobs(),a.physical);audit()
    else:audit()

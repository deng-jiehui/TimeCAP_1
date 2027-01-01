"""Reflect on a refused or ungrounded lookup using observable, early error associations.

The agent experiments with substitute descriptors before adopting any of them. Abstention remains
available on every proposal. Free prose is never executed as a command.
"""
from value_expansion import (IDEAS,ROOT,STAMP,informative,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,
       ArgumentParser,monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,
       save_npz,fixed,SPEC,training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,
       moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,
       STATION,ARTICLE,VIEW,MIN,periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,
       re,legacy,write,request,REVISION,SYSTEM,LIMIT,verify,CONNECTIONS,SERVICE,ALMANAC,shelf,response,schedule,
       MARKET,REGULAR,aligned,NAMES,VERSIONS,proposals,symbols,reports)
from value_antecedent import groups,feedback,examples,series
from value_expansion import facts,short
import value_expansion,value_antecedent

DEST=ROOT/'laboratory.json'
DRAWS=('prior','skill','placebo')
LENSES=dict(analogue='a closely related independent lead',opposite='a movement challenging the most obvious explanation',
            wide='a common underlying shock',alternative='an underused independent confirmation')
CAPS=(5,10,15,30,60,120,240,390,720,1440)
CUES={'intraday':'markets','terminal forecast':'phrase','calendar':'calendar'}
RANGE={'calendar':'Check one public item for the target date, including constraints on observation.',
       'markets':'Use an archive identifier to find a timed market dislocation in a second instrument.',
       'phrase':'Check one dated forecast for a combination of reported phenomena.'}


@lru_cache(7)
def signals(t):
    h,z=history(t,'fit')
    p=h['p'];residue=np.eye(p.shape[-1])[h['y']]-p
    signals_=[]
    for code in NAMES:
        if code not in MARKET:continue
        bid,ts=aligned(code,h['times'])
        for minutes in CAPS:
            change=100.*np.log(bid[:,-1]/bid[:,-1-minutes//5])
            avail=np.isfinite(change)
            if avail.sum()<MIN:continue
            central=np.nanmedian(change)
            scale=np.nanmedian(abs(change-central))
            if scale<1.e-9:continue
            x=((change[avail]-central)/scale).clip(-3.,3.)
            x-=np.mean(x)
            difference=(x@residue[avail])/np.sqrt(1.+(x*x)@(p[avail]*(1.-p[avail])))
            signals_.append((code,minutes,difference))
    return signals_


def date_access(t):
    h,z=history(t,'fit')
    return any(shelf(data(t),j)for j in h['ix'])


@lru_cache(7)
def subjects(t):
    services={x['service']for x in library(t)}
    out=[]
    if date_access(t):out+=['calendar']
    if 'intraday'in services and signals(t):out+=list(LENSES)
    if 'terminal forecast'in services:out+=['phenomena']
    return out


def lane(name):
    return 'markets'if name in LENSES else 'phrase'if name=='phenomena'else 'calendar'


def related(t,c,mode):
    level=1. if mode=='skill'else -1.
    top=[]
    for code,minutes,v in sorted(signals(t),key=lambda a:-abs(a[2][c])):
        if any(x[0]==code for x in top):continue
        sign='rise'if level*v[c]>0. else 'fall'
        top.append((code,minutes,sign,v[c]))
    return ', '.join(f'{code} {sign} over {minutes} minutes (strength {abs(s):.1f})' for code,minutes,sign,s in top[:4])


def message(t,c,name,version):
    purpose=lane(name);choice=SPEC[t]['classes'][c]
    lines=['You design retrospective searches in a dated public archive. '+SPEC[t]['question'],
        CONTRACT[frequency(t)],'The background already has '+', '.join(fixed(t))+'.',
        'Design one event query that is worth backtesting for the outcome "'+choice+
        '" missed by the existing forecast. No current values or actual date are known.',
        RANGE[purpose]]
    if version!='prior':
        last=proposals()[t][purpose]['training']
        lines.append('Previous attempt: '+last+'. Revise or reject it using the evidence below.')
    if name in LENSES:
        registry=CONNECTIONS if name=='alternative'else NAMES
        if version!='prior':
            lines.append('Associations preceding surprises of this type in historical data: '+related(t,c,version)+'. '
                 'Different periods are possible. Most associations will not generalize.')
        lines.append('A market proxy is usable if it plausibly conveys '+LENSES[name]+'.')
        lines.append('Public historical instrument directory: '+', '.join(k+'='+v for k,v in registry.items())+'.')
        lines.append('Write one query as SYMBOL, horizon in minutes, and free event phrase naming the unusual move. '
              'Use an available six-letter code and one duration from '+','.join(map(str,CAPS))+
              '. Example format: SYMBOL 60 sharp rise. No explanation.')
    elif name=='calendar':
        if version!='prior':
            h,_=history(t,'fit');u=data(t)
            rows=[]
            for key in SERVICE:
                m=np.array([i for i,j in enumerate(h['ix'])if key in shelf(u,j)and response(u,j,shelf(u,j)[key])],int)
                if len(m)<2:continue
                surprise=np.sum((h['y'][m]==c)-h['p'][m,c])/np.sqrt(len(m))
                rows.append((key,len(m),float(surprise)*(1.if version=='skill'else -1.)))
            lines.append('Positive means this class exceeded the expectation on planned dates: '+
                   ', '.join(f'{k} ({n} dates, {x:+.2f})'for k,n,x in rows)+'.')
        lines.append('Available subjects: '+'; '.join(SERVICE)+'.')
        lines.append('Write one search string. Include a distinctive exact subject phrase and the mechanism to check. '
                'Never infer whether an item is scheduled today. No actual date or year.')
    else:
        names='terminal terminal forecast'
        words=examples(t,names,c,dict(prior='blank',skill='trained',placebo='scrambled')[version])
        lines.append('Available airport forecast wording for the next 24 hours: '+words+'.')
        if version!='prior':lines.append('Positive strength favors the outcome after controlling for existing forecasts. '
             'Brief and partial evidence may mislead. Include vicinity if relevant.')
        lines.append('Author a compact Boolean query for the bulletin. Answer with a comma-separated list '
             'of up to six exact weather codes. Any one listed code must be a useful signal by itself. '
             'Retain intensity signs where appropriate. No scores.')
    lines.append('Output only the query. You may instead answer STOP if there is no credible use.')
    return '\n'.join(lines)


def key(name,c):return name+'/'+str(c)


@lru_cache(1)
def jobs():
    return {t:{key(name,c):{v:message(t,c,name,v)for v in DRAWS}
              for name in subjects(t)for c in range(len(SPEC[t]['classes']))}for t in TASKS}


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),data=sha(STAMP),last=sha(IDEAS),
        calendar=sha(ALMANAC),variants=list(DRAWS),catalogue=NAMES,model=REVISION,temperature=0.,top_p=1.,
        tokens=LIMIT,system=digest(SYSTEM),availability={t:subjects(t)for t in TASKS},
        modules=[sha(Path(m.__file__))for m in (value_expansion,value_antecedent)])


@lru_cache(1)
def raw_():return verify(DEST,jobs(),cfg())


def codes(text):
    assets=symbols(text)
    minutes=re.findall(r'(?<![.\d])(\d{1,4})(?![.\d])',text)
    periods_=[int(w)for w in minutes if int(w)in CAPS]
    if len(assets)==len(set(periods_))==1:return assets[0],periods_[0]
    return '',0


def entries():
    items=raw_()
    for t in TASKS:
        for name in subjects(t):
            for c in range(len(SPEC[t]['classes'])):
                for v in DRAWS:
                    text=clean(items[t][key(name,c)][v])
                    symbol,length=codes(text)if name in LENSES else ('',0)
                    yield dict(task=t,topic=name,focus=c,version=v,query=text,symbols=symbol,duration=length,
                         eligible=t in informative(),stopped=text.strip(' .').upper()=='STOP',lane=lane(name))


def log():
    f=DEST.with_name('authored.json');r=f.with_suffix('.csv')
    if f.exists():assert read(f)['input']==sha(DEST)and read(f)['file']==sha(r);return
    rows=list(entries())
    publish(f,dict(input=sha(DEST),file=table(r,rows),utc=utc()))
    print(utc(),len(rows),'stopped',sum(x['stopped']for x in rows),
          'assets',Counter(x['symbols']for x in rows if x['symbols']))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('op',choices=('prepare','write','audit'));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.op=='prepare':print(utc(),len(request(jobs())[0]))
    elif a.op=='write':
        # GPU verification checks RTX 3090 UUID and physical 0->2 / 1->3 mapping on ustc.
        write(DEST,cfg(),jobs(),a.physical);log()
    else:log()

"""Plan complementary evidence searches without reading the current archive.

As-of memory compares two dated intervals. A contemporary fact must add more than
a similarly available *older* version to receive strong support in the prompt.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

OFFICE=HOUSE/'planning'
PLAN=OFFICE/'origins.json'
PREFIX='cal'
NUM=3
DRAWS=('open','catalogue','lesson','shuffled')
REPORTS=18
TEMPER=.2
EVIDENCE=('each','common','fresh','age','utility','price')


def statistics(p,e,x):
    # Rows are aligned to the same outcome and forecast state before and after time replacement.
    delta=e[:,None]*x
    return delta.sum(0)/np.sqrt(GAP+(p[:,None]*x*x).sum(0))


@lru_cache(200)
def support(t,a,b,stage=PREFIX):
    d=witnesses(t,stage);base_=history(t,stage)[0]
    p=base_['p'];e=(base_['y']==a)*1.-(base_['y']==b)*1.-(p[:,a]-p[:,b])
    v=(p[:,a]+p[:,b]-(p[:,a]-p[:,b])**2).clip(0.)
    x=d['fit'];ok=d['visible'];time=base_['times']
    shifts=np.clip(time.searchsorted(time,'left')-1,0,None)
    admitted=(time[shifts]<time)[:,None]&ok&ok[shifts]
    now=np.where(admitted,x,0.);old=np.where(admitted,x[shifts],0.)
    fresh=statistics(v,e,now-old);age=statistics(v,e,old)
    each=d['by_vs'][:,:,a,b];common=shared(each)
    utility=abs(common)*np.maximum(0.,np.sign(common)*fresh)
    raw=np.asarray([r['cost']for r in entries(t)],float)
    return dict(each=each,common=common,fresh=fresh,age=age,utility=utility,price=raw)


def sort_value(a,metric):
    if metric=='fresh':return a['utility']
    if metric=='repeat':return abs(a['common'])
    if metric=='last':return abs(a['each'][-1])
    if metric=='first':return abs(a['each'][0])
    if metric=='all':return abs(a['each'].sum(0))
    if metric=='cost':return a['utility']/np.sqrt(a['price'])
    raise KeyError(metric)


def one_per(rows,scores,allowed=None):
    candidates=np.arange(len(rows))if allowed is None else np.asarray(allowed,dtype=int)
    order=candidates[np.argsort(-scores[candidates],kind='stable')]
    used=set()
    for i in order:
        issuer=rows[i]['issuer']
        if issuer in used:continue
        used.add(issuer)
        yield int(i)


def term(r):
    a=r['axis'].replace('forecast hours ','').replace(' after decision','h').replace('minutes','min')
    title=r['issuer']
    if title==a:a=''
    w=r['word']
    return clean(' '.join([title,a,w]))


def chances(t,a,b):
    r=support(t,a,b)
    val=sort_value(r,'fresh')+TEMPER*abs(r['common'])
    return tuple(one_per(entries(t),val))[:REPORTS]


def menu(t,a,b,kind):
    rows=entries(t)
    opts=chances(t,a,b)
    u=support(t,a,b)
    rs=np.random.default_rng(SEED+100*a+10*b)
    order=rs.permutation(opts)
    guide=np.roll(order,1)if kind=='shuffled'else order
    texts=[]
    for j,k in zip(order,guide,strict=True):
        item=term(rows[j])
        if kind in ('shuffled','lesson'):
            vals=[*u['each'][:,k],u['fresh'][k]]
            note=' ('+' '.join(f'{x:+.1f}'for x in vals)+')'
        else:note=''
        texts.append(item+note)
    return '\n'.join(texts)


def task(t,a,b,kind):
    question=SPEC[t]['question'];A,B=[SPEC[t]['classes'][i]for i in (a,b)]
    lines=['You are planning a search in an archive as of a forecast cutoff. '+question,
           CONTRACT[frequency(t)],'Already known: '+', '.join(fixed(t))+'.',
           f'The current call is "{A}". Its strongest alternative is "{B}".',
           'Choose up to three evidence sources to verify which is more likely, using distinct mechanisms. '
           'Avoid copies of the same signal or incidental common words. This is a plan with no current observations.']
    if kind!='open':
        lines.append('Suggestions from the historical archive. You can also name other topics.')
        if kind in ('lesson','shuffled'):
            lines.append(f'Signed excess for "{A}" vs "{B}" from a HIGH reading: first period, second period, '
                   'and contrast to the previous issue. Prefer a large consistent sign in all three. '
                   'Both signs can be useful. Correlation may be accidental. Use domain judgment.')
        lines.append(menu(t,a,b,kind))
    lines.append('Reply on one line only: short English search phrases separated by semicolons. '
                 'Include one distinctive issuer, location or ticker and the specific event or reading per phrase. '
                 'Do not print scores, dates, quotes or explanations. If nothing worthwhile is available, answer STOP.')
    return '\n'.join(lines)


def key(a,b):return str(a)+'-'+str(b)


def pairs(t):
    if t not in informative():return ()
    return tuple(permutations(range(len(SPEC[t]['classes'])),2))


@lru_cache(1)
def requests():
    return {t:{key(a,b):{v:task(t,a,b,v)for v in DRAWS}for a,b in pairs(t)}for t in TASKS}


def cfg():
    return dict(code=sha(Path(__file__)),inputs=sha(quotes(PREFIX)),known=sha(BOOK),seed=SEED,seeds=list(SEEDS),
         versions=list(DRAWS),model=REVISION,temperature=0.,top_p=1.,output=LIMIT,system=digest(SYSTEM),
         proposals=REPORTS,max_sources=NUM,reference=PREFIX,clock={t:int(limit(t,PREFIX))for t in TASKS},
         dependencies=[sha(Path(m.__file__))for m in (value_witnesses,value_atlas)])


@lru_cache(1)
def raw():return verify(PLAN,requests(),cfg())


def run():
    results=raw()
    rows=[dict(task=t,pair=pair,version=v,text=clean(text))for t,g in results.items()for pair,opts in g.items()
                  for v,text in opts.items()]
    f=OFFICE/'written.json'
    if f.exists():
        d=read(f);assert d['from_file']==sha(PLAN)and d['table']==sha(f.with_suffix('.csv'))
        return
    publish(f,dict(from_file=sha(PLAN),table=table(f.with_suffix('.csv'),rows),utc=utc()))
    print(utc(),len(rows),sum(r['text'].strip(' .')=='STOP'for r in rows),'declines')


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('op',choices=('plan','write','verify'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.op=='plan':
        work,_=request(requests())
        print(len(work),max(len(prompt)for prompt,_ in work.values()))
    elif a.op=='write':
        # Physical 0/1 correspond to logical 2/3. write checks the RTX 3090 identity before loading.
        write(PLAN,cfg(),requests(),a.physical);run()
    else:run()

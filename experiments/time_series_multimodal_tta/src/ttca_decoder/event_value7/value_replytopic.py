"""Learn which new question to ask after discovering that a previous free query may be unanswerable."""
from value_replyprobe import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,
    GROUPS,SIGNED,LEVELS,geography,matrix,save_npz,
    district,stations,signals,ticket,CHECK,EXTRA,
    ISSUED,OBSERVED,TAG,ASSET,DERIVATIVE,TURN,LAGS,OFFERS,ABOUT,mark,offer,responses,
       training,stats,vote,SPEC,informative,STAMP,state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,
       CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,
       TOL,possible,ENOUGH,weights,amounts,pay,metadata,write_file,normal,MIN,EPS,RIDGE,control,START,
       TRAIN_WIDTH,STAGES,ROOT_,FIRST_PASS,ALIGNED,PANEL,DATES,prior,combine,subset_,
       eligible,records,packets,valid,centered,batches,enabled,earned,current,
       LOG,names,counts,flags,quantities,measured)
from value_incrementask import (context,READY,IDLE,FIRST,WORDS,decode,merge,verify,request,SYSTEM,
    REVISION,LIMIT,trace,submit,settings,parsed,confirm,accepted,questions,file as original)
from value_replybank import SCALE,HISTORY,HORIZON,FUNDLENGTH
import value_replyprobe,value_incrementask,value_replybank

STOP='STOP'
RETRY='propose'
PREP=OUTPUT/'retry'
DRAFT='draft'
PLAN='plan'
WORD='express'
FINAL='seal'
CHOICES=(TRAIN,CLOSE)
LIMITS=7
SUMMARY='cases'
DECIDE=('Propose the one question whose answer could most help distinguish the two outcomes. '
 'You can change the subject completely or keep the original. No answer known in advance. '
 'Charge one request even if unavailable. If expected benefit is not positive, reply STOP. '
 'Otherwise write a specific search topic using a named object, quantity and horizon. '
 'No conclusion, prediction, explanation or live value. Use 4 to 16 English words only.')
TYPE=('Turn the topic into one concise keyword search in the archive. Use the exact instrument or station '
 'and column name from the catalog if it answers this request. Do not replace the object, statistic, '
 'threshold, direction or interval. If not listed or already exact, reply KEEP. '
 'Otherwise return just the query text, 3 to 16 words.')


def address(r):
    label=r['key'].split('_')[0].upper()
    return label+' '+r['instrument'] if label not in ('SGX','US')else r['instrument']


def headings(t):return [address(r)+' '+col for r in offer()[t]for col in r['columns']]


@lru_cache(7)
def index(t):
    groups=defaultdict(list)
    for r in offer()[t]:groups[r['kind']].append(r)
    text=[]
    for k,rs in groups.items():
        assert all(v['columns']==rs[0]['columns']for v in rs)
        columns=rs[0]['columns']
        if k==ISSUED:
            columns=[c.replace(SCALE[0],'X')for c in columns[:3]]
            dates='24h total precipitation forecast including snow. X is one of '+', '.join(SCALE)
        elif k==OBSERVED:dates=f'Latest {HISTORY} hourly reports available'
        elif k==TAG:dates='Actual local day or day to issue time, not rolling'
        elif k==ASSET:dates=f'Last {FUNDLENGTH} minutes ending {HORIZON} min before US close, funds and notes only'
        elif k==DERIVATIVE:dates='Latest published daily futures sessions, not intraday'
        else:raise ValueError(k)
        text.append(', '.join(address(v)for v in rs)+'. '+dates+'. Fields: '+' / '.join(columns)+'.')
    return '\n'.join(text)


def samples(r,phase):
    j=r['phase']==phase
    return {k:v[j]for k,v in r.items()}


def options(history,p):
    a=bids(history,p,'global');b=bids(history,p,PURCHASE)
    return (a+b)/2.


def diverse(choices,top,limit):
    # Before the first score is revealed, do not let nearby stations with the same quantity crowd out new ideas.
    seen=set();ans=[]
    for j in top:
        if len(ans)>=limit:break
        fields=choices[j]
        unit=fields['kind'],fields['column']
        if unit in seen:continue
        seen.add(unit)
        ans.append(int(j))
    return ans


def response_(r,j):
    return dict(key=j,net=float(r['net'][:,j].sum()),profit=float(r['brier'][:,j].sum()),
                observed=int(r['hit'][:,j].sum()),used=int(r['active'][:,j].sum()))


def folders(s,step):return PREP/s/(step+'.json')


def config(s):
    assert s in CHOICES
    return dict(s=s,code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),base=sha(original(s,'accepted')),
                index=sha(ABOUT),opportunities=sha(LOG),trail=sha(MATCHED),background=PRIMARY,
                members=[sha(Path(v.__file__))for v in (value_replyprobe,value_incrementask,value_replybank)])


def description(t,d):
    return [headings(t)[v['key']]+' net fixes %+.2f, gain %+.4f, observed %d.'%(v['net'],v['profit'],v['observed'])
            for v in d]


def group(t,s):
    if not enabled(t):return {}
    z=prior(t,s)
    q=questions(s)[t];opportunity=possible(z)
    todo=np.flatnonzero(opportunity)
    assert set(map(str,todo))==set(q)
    history=samples(quantities(t),0)
    through=int(max(combine(t)['end'][history['index']]))
    assert through<min(z['times'])
    prices=options(history,z['p'].mean(0))
    catalog=names(t);l=trace(t,s);d={}
    for i in todo:
        main=q[str(i)][FIRST]['query']
        first=context(t,z,i)
        intro=[*first[:5],first[6],'Already checked: '+(', '.join(l[i])or 'nothing else')+'.',
           'First idea: '+main+'. Data availability for that exact idea is not guaranteed.',
           'Searchable records in the expanded archive. Similar names and proxies are different objects.',index(t)]
        use=np.flatnonzero(prices[i]>0.)
        show=diverse(catalog,use[np.argsort(-prices[i,use],kind='stable')],LIMITS)
        v=[response_(history,j)for j in show]
        lessons=['Examples of earlier search experience. Gains are summed reductions of probability loss. '
           'Net fixes subtract spoiled decisions. Other questions are allowed.',*description(t,v)]
        summary=intro+lessons
        d[str(i)]=dict(id=str(z['ids'][i]),cut=int(z['times'][i]),through=through,original=main,
            intro=intro,examples=v,context=summary,prompt='\n'.join([*summary,DECIDE]))
    return d


def prepare(s):
    f=folders(s,SUMMARY);tic=monotonic();spec=config(s)
    if f.exists():cases(s);return
    data_={t:group(t,s)for t in TASKS}
    publish(f,dict(config=spec,jobs=data_,hash=digest(data_),utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,{t:len(g)for t,g in data_.items()})


@lru_cache(2)
def cases(s):
    q=read(folders(s,SUMMARY));assert q['config']==config(s)and q['hash']==digest(q['jobs'])
    return q['jobs']


def topic(s):return {t:{i:{RETRY:r['prompt']}for i,r in g.items()}for t,g in cases(s).items()}


def question(t,r):return '\n'.join([SPEC[t]['question'],index(t),'Topic: '+r['query'],TYPE])


def words(d):
    return {t:{i:{arm:question(t,r)for arm,r in jobs.items()if r['status']==READY}
            for i,jobs in g.items()}for t,g in d.items()}


def schema(s,batch):return settings(folders(s,SUMMARY),batch,config(s))


def proposals(s):
    k=topic(s)
    return parsed(verify(folders(s,DRAFT),k,schema(s,k)))


def sealed(s):
    q=proposals(s);jobs=words(q)
    return merge(q,verify(folders(s,WORD),jobs,schema(s,jobs)))


def signature(s):return dict(config=config(s),data=[sha(folders(s,k))for k in (SUMMARY,DRAFT,WORD)])


def read_query(s):return accepted(folders(s,FINAL),signature(s))


def run(s,k,physical):
    if k==PLAN:prepare(s)
    elif k in (DRAFT,WORD):
        b=topic(s)if k==DRAFT else words(proposals(s))
        submit(folders(s,k),schema(s,b),b,physical)
    elif k==FINAL:confirm(folders(s,k),signature(s),sealed(s))
    else:raise KeyError(k)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('stage',choices=CHOICES)
    ap.add_argument('step',choices=(PLAN,DRAFT,WORD,FINAL))
    ap.add_argument('--physical',choices=(0,1),type=int)
    x=ap.parse_args();run(x.stage,x.step,x.physical)

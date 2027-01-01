"""Turn actual settled error reductions into open research questions. All arms see the same public tools."""
from value_data import (np,Path,read,sha,digest,monotonic,utc,publish,save_npz,table,ArgumentParser,
   SEED,SEEDS,TASKS,SPEC,OUT,CACHE,DAY,lru_cache,Counter,defaultdict,data,SETUP,
   training,vote,stats,prefix,input_path,limits)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_pricedesk import (SHELF,AREA_,SIGNED,PREVIOUS,CASH,OPTION,ADDED,EARLY,TRAIN,CLOSE,
       PHASES,ALL,catalogue,get,DELIVERY)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_purchases import weights,value,ENOUGH,post_value
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_firmness import origin,PRIOR,PRIMARY
from value_backcast import delivery,absent,moved
from value_reachability import band,possible
import value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate
from value_wager import COST,PAID,setup,prices,joined,utility,frames
from value_seek import (write,request,REVISION,SYSTEM,LIMIT,w)
from value_recipe import verify
from value_topicviews import stemming
from value_speechbank import BLOCK as STOPWORDS
import value_wager,value_seek,value_recipe,value_topicviews
import re,json

FOLDER=AREA_/'editor'
CASES=FOLDER/'cases.json'
SUBJECT=FOLDER/'topics.json'
GROUND=FOLDER/'searches.json'
PROPOSE='rewards'
SHIFT='shifted'
NOSCORE='omitted'
UNTOLD='untrained'
SIMPLE='mechanical'
COLD=(UNTOLD,NOSCORE)
WROTE=(PROPOSE,SHIFT,NOSCORE,UNTOLD)
NUM=8
PAGES=3
GOALS=('Identify a timely event that could distinguish the outcomes.',
       'Name a concrete measurable warning sign the routine view may have missed.',
       'Check a plausible counterexample to the current judgement, possibly in a different publication.')
FAMILY='time ordered pre-issue net score'
RULE='Return one short searchable investigation topic in English, 3 to 12 words. No dates, codes for row numbers, or explanation. You may use other terms. Say STOP for insufficient evidence.'
AGAIN='Write the exact search string for the archive. Use literal instrument or publisher and specific measurement, time span and aggregation where useful. Preserve the topic. No dates, reasoning or item numbers. Respond with only 2 to 12 search words or STOP.'
MAX_TOKENS=20


def caption(r):
    m=[r['source'],r['field'],r['quantity']]
    if r['summary']!='observed':m.append(r['summary'])
    if r['family']in ADDED:
        m.append(str(r['window'])+' min'if r['window']else 'whole session')
    elif r['axis']!='interval':
        m.append('over '+str(r['window'])+' '+r['axis']+' steps')
    return ' '.join(m)


def context(t):
    return SPEC[t]['question']+'\nAlready used: '+', '.join(data(t)['fields'])+'.'


def first(t):
    raw=prices(t)
    ok=raw['block']==0
    data_={k:v[ok]for k,v in raw.items()}
    assert len(data_['index']) and data_['settled'].max()<state(t,TRAIN)['times'].min()
    return data_


def price(d,which,a,b):
    n=len(d['truth']);e=d['p']
    if which=='all':w=np.ones(n)
    else:
        # Only information available before reading a response.
        w=np.sqrt(e[:,a]*e[:,b])
        if which=='contrary':w*=.25+e[:,b]
        w=w/np.maximum(EPSILON,w.mean())
    amount=w@d['brier'];net=w@d['net']
    worth=value(d['brier'],d['net'],d['active'],w[None])[0][0]
    return worth,amount,net


def unique(idx,meta,limit,per):
    count=Counter();found=[];used=set()
    for j in idx:
        x=meta[j];p=x['source']
        key=(p,x['field'])
        if key in used or count[p]>=per:continue
        used.add(key);count[p]+=1;found.append(int(j))
        if len(found)>=limit:break
    return found


def draw(t):
    if t not in informative():return {}
    meta,offset,_=catalogue(t);d=first(t)
    y=d['truth'];assert np.all(y>=0)
    levels=SPEC[t]['classes'];k=len(levels)
    hits=d['available'].sum(0)
    valid=np.flatnonzero(hits>=ENOUGH)
    if not len(valid):return {}
    rank={j:digest([SEED,t,int(j)])for j in valid}
    common=sorted(valid,key=lambda j:(-hits[j],rank[j]))
    results={}
    for a in range(k):
        for b in range(k):
            if a==b:continue
            for page,(op,goal) in enumerate(zip(('all','pair','contrary'),GOALS)):
                score,savings,net=price(d,op,a,b)
                ordered=sorted(valid,key=lambda j:(-score[j],-savings[j],rank[j]))
                # Change only the printed feedback in the score-removal/placebo arms.
                # The separate untrained list cannot exploit the outcomes via its candidate menu.
                scope=unique(ordered,meta,NUM,2)
                if page:
                    prior=set(results[f'{a}_{b}_0']['candidates'])
                    alternatives=unique([j for j in ordered if j not in prior],meta,NUM,1)
                    if alternatives:scope=alternatives
                blank=unique(common if not page else sorted(valid,key=lambda j:digest([page,a,b,rank[j]])),
                               meta,NUM,2)
                order=sorted(scope,key=lambda j:rank[j]);blind=sorted(blank,key=lambda j:rank[j])
                support=[int(hits[j])for j in order]
                results[f'{a}_{b}_{page}']=dict(a=a,b=b,page=page,op=op,focus=goal,before=int(d['settled'].max()),
                   n=len(y),candidates=order,neutral=blind,topic=scope[0],available=support,
                   private=[[float(savings[j]),float(net[j])]for j in order],
                   accepted=[int(j)for j in order if score[j]>EPSILON],
                   market=[int(j)for j in order if j>=offset])
    return results


def settings():
    return dict(code=sha(Path(__file__)),preflight=sha(STAMP),target=sha(PAID),archive=sha(SIGNED),
         size=NUM,seed=SEED,seeds=list(SEEDS),tools=sha(Path(value_wager.__file__)),width=ENOUGH)


def prepare():
    cfg=settings();tic=monotonic()
    if CASES.exists():assert read(CASES)['spec']==cfg;return
    packets={t:draw(t)for t in TASKS}
    print(utc(),{t:len(x)for t,x in packets.items()})
    publish(CASES,dict(spec=cfg,items=packets,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def cases():
    x=read(CASES);assert x['spec']==settings();return x['items']


def show(r,tag):
    return r['neutral']if tag==UNTOLD else r['candidates']


def text(t,row,tag):
    labels=SPEC[t]['classes'];meta=catalogue(t)[0]
    use=show(row,tag);v=tag in (PROPOSE,SHIFT)
    lines=[context(t),'Current risk: confusing '+labels[row['b']]+' with '+labels[row['a']]+'.',
              row['focus'],'Sample of searchable observations (you may depart from these):']
    if v:
        lines.append('Net probability loss saved and net judgments repaired after '+str(row['n'])+
                ' earlier trials. Positive values are better. Historical associations may be spurious.')
    evidence=row['private']
    if tag==SHIFT:
        cut=max(1,len(evidence)//2)
        evidence=evidence[cut:]+evidence[:cut]
    for h,i in enumerate(use):
        x=caption(meta[i])
        if v:x+='  saved %.3f repaired %+.1f'%tuple(evidence[h])
        lines.append(x)
    return '\n'.join(lines+[RULE])


def decode(raw):
    status,value=w.decode(raw)
    if status!='search':return status,''
    if len(value.split())>MAX_TOKENS:return 'invalid',''
    return status,value


def jobs(name):
    if name=='subject':
        return {t:{i:{q:text(t,r,q)for q in WROTE}for i,r in row.items()}for t,row in cases().items()}
    earlier=verify(SUBJECT,jobs('subject'),cfg('subject'))
    result={t:{}for t in TASKS}
    for t,items in earlier.items():
        meta=catalogue(t)[0]
        for i,r in items.items():
            result[t][i]={};record=cases()[t][i]
            for k,v in r.items():
                action,subject=decode(v)
                if action!='search':continue
                lines=[context(t),'Research topic: '+subject,'Examples from the public index:']
                lines.extend(caption(meta[j])for j in show(record,k))
                result[t][i][k]='\n'.join(lines+[AGAIN])
    return result


def cfg(name):
    return dict(cases=sha(CASES),prior=sha(SUBJECT)if name=='rewrite'else None,
             schema=sha(Path(__file__)),lookup=name,model=REVISION,temperature=0.,top_p=1.,
             limit=LIMIT,system=digest(SYSTEM),writer=sha(Path(value_seek.__file__)),
             seed=SEED,seeds=list(SEEDS))


def proposals():
    a=verify(SUBJECT,jobs('subject'),cfg('subject'))
    b=verify(GROUND,jobs('rewrite'),cfg('rewrite'))
    for t,queue in cases().items():
        for j,entry in queue.items():
            for tag in WROTE:
                first=decode(a[t][j][tag])
                second=decode(b[t][j][tag])if tag in b[t][j]else ('unused','')
                yield t,j,entry,tag,first,second


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('prepare','subject','rewrite','summary'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='summary':
        print(utc(),dict(Counter((tag,first[0],second[0])for _,_,_,tag,first,second in proposals())))
    else:
        q=jobs(a.mode);print(utc(),len(request(q)[0]),'distinct prompts',flush=True)
        if a.physical is not None:write(SUBJECT if a.mode=='subject'else GROUND,cfg(a.mode),q,a.physical)

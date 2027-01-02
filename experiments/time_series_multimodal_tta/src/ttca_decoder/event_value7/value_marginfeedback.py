"""Show the expected and realized results of the receiver that will actually act, including no-op choices."""
from value_marginledger import (LOCK,SPACE,STUDY,SEED,SEEDS,TASKS,sha,Path,read,publish,table,digest,
       READY,RETRY,WORDS,CLOSE,prior,read_query,resolve,elapsed,enabled,headings,names,history,
       combine,choose,load,possible,utc,np,ArgumentParser,Counter)
from value_replytrain import (LEVERS,SIGN,ASSIGNMENTS,FACTUAL,HIDDEN,BACKWARD,TRUST,FINAL,PLAN,WORD,
       words,verify,settings,submit,merge,confirm,accepted,cases,split,parsed,monotonic,lru_cache)
from value_replytopic import diverse
import value_replytrain,value_marginledger,value_replymatch,value_replytopic

HOME=SPACE/'offer'
OFFERS=6
OVERLAP=2
PURPOSE=('Default decision STOP: retain this forecast for free. You may instead buy one extra observation. '
    'Its value is uncertain. Stop if there is no credible improvement. Do not order irrelevant proxies. '
    'A past gain can be a coincidence. Think about which fact would resolve this specific forecast. '
    'Give STOP or write your own precise short search for a subject and quantity, even outside these '
    'examples. Include archive name and exact field wording where available. Do not add a live value. '
    '3 to 16 words, nothing else.')


def display(label,a):
    return dict(label=label,net=float(a[1]*100),gain=float(a[2]*100),flips=int(a[3]),admitted=int(a[4]))


def rows(z,previous,old,clues,labels):
    top=[int(j)for j in np.argsort(-z[:,0],kind='stable')if z[j,0]>0.]
    direct=diverse(clues,top,OFFERS)
    rejected=[int(j)for j in np.argsort(-previous,kind='stable')if previous[j]>0. and j not in direct]
    flagged=[] if old<0 else [old]
    # Always include the current projected leader, plus historical alternatives in the same sort order.
    show=sorted(set(direct+rejected[:OVERLAP]+flagged))
    return [display(labels[j],z[j])for j in show]


def feedback(r,sign):
    a=r['practice'];mask='unavailable'
    actual=mask if sign==0 else 'net %+.2f, gain %+.4f'%(sign*a['net'],sign*a['gain'])
    intro=[*r['intro'],'Last draft: '+r['old']+'. Its indexed quantity: '+r['matching']+'.',
       'The receiver may retain the original after reading. On earlier comparable dates the search policy '
       'requested %d answers, accepted %d, changed class on %d: '%(a['orders'],a['used'],a['flips'])+actual+'.',
       'Replaying historical answers at the current decision threshold AFTER the receiver may keep the forecast. '
       'Net is estimated decisions fixed minus spoiled per 100. Gain is estimated drop in probability loss per 100. '
       'Positive values are better for BOTH. No live measurements. Zero effects cannot help.',
       'STOP: net 0, gain 0.']
    for q in r['choices']:
        effect=mask if not sign else 'net %+.4f, gain %+.5f'%(sign*q['net'],sign*q['gain'])
        intro.append(q['label']+': '+effect+', could change class on %d/%d.'%(q['flips'],r['n']))
    return '\n'.join([*intro,PURPOSE])


def prepare(t):
    if not enabled(t):return {}
    z=prior(t,CLOSE);data=load(t)
    assert np.array_equal(data['ids'],z['ids'])
    h=history(t)
    p=read_query(CLOSE)[t]
    n=len(elapsed(t)[0]['ids'])
    metrics=dict(orders=sum(k['item']>=0 for k in h),used=int(sum(k['used']for k in h)),
           flips=int(sum(k['changed']for k in h)),net=sum(k['net']for k in h),gain=sum(k['gain']for k in h))
    labels=headings(t);clues=names(t)
    fee=data['effects'];old=data['previous']
    last=int(combine(t)['end'].max())
    assert max(v['time']for v in h)<last<min(z['times'])
    groups={}
    for i,k in cases(CLOSE)[t].items():
        j=int(i)
        a=p[i][RETRY];b=p[i][RETRY+WORDS]
        unit,status=resolve(t,a,b)
        choices=rows(fee[j],old[j],unit,clues,labels)
        text=k['intro'][:7]+k['intro'][8:]
        groups[i]=dict(id=k['id'],time=int(z['times'][j]),through=last,old=a['query']or a['status'],
            matching=labels[unit]if unit>=0 else 'no matching object or field',
            choices=choices,practice=metrics,intro=text,n=n)
    return groups


def dest(k):return HOME/(str(k)+'.json')


def config():
    return dict(script=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,prices=sha(LOCK),practice=sha(STUDY),
             components=[sha(Path(v.__file__))for v in (value_replytrain,value_marginledger,
                         value_replymatch,value_replytopic)])


def plan():
    if dest(PLAN).exists():episodes();return
    tic=monotonic();cfg=config();g={t:prepare(t)for t in TASKS}
    publish(dest(PLAN),dict(config=cfg,entries=g,hash=digest(g),utc=utc(),seconds=monotonic()-tic))
    print(utc(),{t:len(y)for t,y in g.items()},[len(value_replytrain.request(k)[0])for k in prompts()])


@lru_cache(1)
def episodes():
    d=read(dest(PLAN))
    assert d['config']==config()and d['hash']==digest(d['entries'])
    return d['entries']


@lru_cache(1)
def prompts():
    return split({t:{i:{k:feedback(r,SIGN[k])for k in ASSIGNMENTS}
           for i,r in g.items()}for t,g in episodes().items()})


def jobs(k):return words(proposals())if k==WORD else prompts()[k]


def specification(k):return settings(dest(PLAN),jobs(k),config()|dict(instance=k))


def finished(k):return verify(dest(k),jobs(k),specification(k))


def generate(k,physical):
    other=None if k==WORD else jobs(1-k)
    submit(dest(k),specification(k),jobs(k),physical,k==1,other)


@lru_cache(1)
def proposals():
    a=[parsed(finished(k))for k in LEVERS]
    result={}
    for t,g in episodes().items():
        result[t]={}
        for i in g:
            pool={k:v for q in a for k,v in q[t][i].items()}
            assert sum(len(q[t][i])for q in a)==len(pool)and set(pool)==set(ASSIGNMENTS)
            result[t][i]={k:pool[k]for k in ASSIGNMENTS}
    return result


def specification_files():return dict(config=config(),files=[sha(dest(k))for k in (PLAN,*LEVERS,WORD)])


@lru_cache(1)
def revised():return accepted(dest(FINAL),specification_files())


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=(PLAN,'0','1',WORD,FINAL))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();k=a.step
    if k==PLAN:plan()
    elif k==FINAL:confirm(dest(FINAL),specification_files(),merge(proposals(),finished(WORD)))
    else:generate(WORD if k==WORD else int(k),a.physical)

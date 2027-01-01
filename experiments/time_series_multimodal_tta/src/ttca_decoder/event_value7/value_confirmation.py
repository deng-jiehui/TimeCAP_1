"""Train a second question on errors of a paid first answer, rather than its standalone score."""
from value_semantic import (SEED,SEEDS,TASKS,ROOT,OUT,Path,read,publish,table,sha,digest,Counter,np,
       monotonic,utc,lru_cache,ArgumentParser,DEPLOY,SPEC,topics,description,archive,settings,opinions,
       mark,result,pick,load,token,context,plan,execute,freeze,review_calibration,policy,prices,semantic,
       TRIAL as PARENT)
from value_relay import (phases,limit,newest,record_ids,effects,MIN,SOURCES,condition,posterior,EPS,
       training,stats,vote,write,request,clean,w,VETO,FINISH)
from value_contracts import strict
from value_locate import slot,signature,expanded,section
from value_data import DAY
from value_transfer import CAP
from value_isolate import cap
from collections import defaultdict
from datetime import datetime,timezone
import value_relay,value_semantic,value_transfer,value_seek

BASE=ROOT/'second'
MODES=('confirm','complete','reconsider','pool')
SCORING=('common','independent','decision','proper','fixes','mixed')
PROPOSALS=('open','lessons')
PENALTY=8.


def orientation(p,q,x):
    # Log odds for the first change, measured using independent evidence. A constant adds no information.
    return ((q-p)*x[None]).sum(-1).mean(0)


def orthogonal(a,b,valid):
    # A common regression for ordered answers. No outcome and no current publication is used.
    v=np.column_stack([np.ones(len(a)),a])[valid]
    return np.linalg.solve(v.T@v+PENALTY*np.eye(v.shape[1]),v.T@b[valid])


def revise(p,a,b,ok,beta,mode):
    q=condition(p,a)
    other=condition(p,b)
    conflict=orientation(p,q,b)<-EPS
    use=ok&np.any(np.abs(b)>EPS,axis=-1)
    if mode=='confirm':after=np.where(conflict[None,:,None],p,q)
    elif mode=='reconsider':after=np.where(conflict[None,:,None],other,q)
    elif mode=='pool':after=.5*(q+other)
    elif mode=='complete':
        independent=cap(b-np.column_stack([np.ones(len(a)),a])@beta)
        after=condition(q,independent)
    else:raise KeyError(mode)
    return np.where(use[None,:,None],after,q)


def changes(z,y,first,last):
    before=posterior(z,first);after=posterior(z,last)
    old=stats(y,before,first)[:,0];new=stats(y,after,last)[:,0]
    k=first.shape[-1]
    actual=np.eye(k)[y]
    benefit=.5*np.mean(np.sum((first-actual)**2-(last-actual)**2,axis=-1),axis=0)
    previous=vote(before,k)==y
    correct=vote(after,k)==y
    saved=int(sum(correct&~previous))
    hurt=int(sum(~correct&previous))
    return dict(proper=float(benefit.sum()),f1=float((new-old).mean()),improved=saved,harmed=hurt,
           moved=int((after!=before).any(0).sum()),n=len(y))


def earlier(t,s,stage,primary):
    z,_,_,d,m=effects(t,stage)
    keep=z['end']<min(limit(t,s),limit(t,'cal')if stage=='fit'else limit(t,s))
    groups=record_ids(d,m)
    defs=topics(t,s)
    pos=np.column_stack([newest(d,groups[tuple(row['key'])],len(keep))[keep]for row in defs])
    subset={k:z[k][:,keep]for k in ('p','pred','slope','off')}
    y=training(t)[z['ix'][keep]]
    assert max(z['end'][keep])<limit(t,s)
    estimates=defaultdict(dict)
    for source in SOURCES:
        signals=np.where((pos>=0)[...,None],m[source][pos],0.)
        primary_signal=signals[:,primary]
        if not np.any(primary_signal):continue
        baseline=subset['p']
        current=condition(baseline,primary_signal)
        reactive=np.any(posterior(subset,current)!=subset['pred'],axis=0)
        for j,entry in enumerate(defs):
            if entry['key'][1]==defs[primary]['key'][1]:continue
            yes=(pos[:,primary]>=0)&(pos[:,j]>=0)
            distinct=(d['body'][pos[:,primary]]!=d['body'][pos[:,j]])&(d['key'][pos[:,primary]]!=d['key'][pos[:,j]])
            ok=yes&distinct
            if ok.sum()<MIN:continue
            change=signals[:,j]
            if not np.any(change):continue
            beta=orthogonal(primary_signal,change,ok)
            row=dict(beta=beta.tolist(),common=int(ok.sum()),changes=int(reactive.sum()),modes={})
            for mode in MODES:
                after=revise(baseline,primary_signal,change,ok&reactive,beta,mode)
                row['modes'][mode]=changes(subset,y,current,after)
            estimates[str(j)][source]=row
    return dict(stage=stage,n=len(y),last=int(z['end'][keep].max()),reports=dict(estimates))


def cost(records,j,mode,rule):
    eligible=[];coefs=[]
    for d in records:
        data=d['reports'].get(str(j),{})
        if 'domestic'not in data:return None
        coefs.append(np.array(data['domestic']['beta']))
        values={k:r['modes'][mode]for k,r in data.items()}
        if rule in ('common','independent'):
            if rule=='independent'and set(SOURCES)!=set(data):return None
            eligible.extend(values.values())
        else:eligible.append(values['domestic'])
    gain=min(v['proper']/v['n']for v in eligible)
    f=min(v['f1']for v in eligible)
    changes_=min((v['improved']-v['harmed'])/v['n']for v in eligible)
    value=0.
    if rule=='decision':value=f
    elif rule=='proper':value=gain
    elif rule=='fixes':value=changes_
    elif rule=='mixed':value=f+gain+changes_
    elif f>0.:value=gain
    if value<=EPS:return None
    return dict(beta=np.mean(coefs,axis=0).tolist(),value=value,f1=f,profit=gain,saved=changes_)


def learn(t,s):
    # Both arms start with the strongest semantic automatic control. The first query is never replaced.
    amount=prices(t,s)['automated']
    if amount.max()<=0.:return dict(first=-1,history=[],menu=[])
    first=int(amount.argmax())
    history=[earlier(t,s,p,first)for p in phases(s)]
    candidates=[]
    for j,topic in enumerate(topics(t,s)):
        for mode in MODES:
            values={r:cost(history,j,mode,r) for r in SCORING}
            if any(values.values()):candidates.append(dict(j=j,mode=mode,values=values))
    return dict(first=first,history=history,menu=candidates)


def receipt(s):return BASE/s/'memory.json'


def config(s):
    return dict(source=settings(s),policy=sha(mark(PARENT,s)),seed=SEED,experience=list(phases(s)),
            program=sha(Path(__file__)),versions=list(MODES),prior=sha(Path(value_semantic.__file__)),
            price=list(SCORING),minimum=MIN,penalty=PENALTY)


def build(s):
    note=receipt(s)
    if note.exists():
        assert read(note)['spec']==config(s)
        return
    tic=monotonic()
    assert not (OUT/'frozen.json').exists()
    memory={};rows=[]
    for t in TASKS:
        experience=learn(t,s)
        memory[t]=experience
        for d in experience['menu']:
            name=topics(t,s)[d['j']]
            row=dict(task=t,j=d['j'],source=name['key'][1],family=name['key'][0],mode=d['mode'])
            rows.append(dict(row,**{r:v['value'] if v else 0. for r,v in d['values'].items()}))
        print(utc(),t,experience['first'],len(experience['menu']),'candidate checks')
    count=table(note.with_suffix('.csv'),rows)if rows else None
    publish(note,dict(spec=config(s),data=memory,signals=digest(memory),summary=count,utc=utc(),seconds=monotonic()-tic))


@lru_cache(3)
def learned(s):
    d=read(receipt(s))
    assert d['spec']==config(s)and d['signals']==digest(d['data'])
    return d['data']


def leaders(t,s,criterion,ordering,mode=None):
    all_=learned(s)[t]['menu']
    sim,_=semantic(t,s);feedback=opinions(s)[t]
    out=[]
    for d in all_:
        item=d['values'][criterion]
        if not item or(mode and d['mode']!=mode):continue
        j=d['j'];op=feedback[j]
        weight={'language':op['mean'][0],'semantic':max(sim[j],0.),'blind':1.,
                'veto':float(op['related'])}[ordering]
        if weight<=EPS:continue
        out.append(dict(j=j,mode=d['mode'],**item,utility=weight*item['value']))
    return sorted(out,key=lambda d:-d['utility'])


def baseline(t,s):
    d=result(PARENT,t,s)
    first=pick(d,'automated')
    fixed=pick(d,'routine')
    z,b,r=load(t,s)
    idx=first['request'][0]
    pos=b['access'][np.arange(len(idx)),idx]
    seen=first['observed'][0]
    signal=np.where(seen[:,None],r['domestic'][pos],0.)
    np.testing.assert_array_equal(condition(z['p'],signal),first['p'])
    reactive=np.any(first['pred']!=fixed['pred'],axis=0)
    assert (seen|~reactive).all()
    return z,b,r,first,signal,reactive


def stamp(v):return datetime.fromtimestamp(int(v),timezone.utc).strftime('%Y-%m-%d %H:%M UTC')


def jobs(t,s):
    z,b,r,first,signal,active=baseline(t,s)
    data={}
    clues=leaders(t,s,'common','language')
    db=expanded()
    labels=SPEC[t]['classes']
    def show(p,i):
        return ', '.join(c+' '+format(u,'.2f')for c,u in zip(labels,p[:,i].mean(0)))
    for i in np.flatnonzero(active):
        j=first['request'][0,i]
        d=db['docs'][b['doc'][i,j]]
        body=b['passage'][i,j]
        part=next(section(d,p)for p in range(len(d['ranges']))if signature(section(d,p))==body)
        assert d['ts']<z['times'][i]
        intro=('Forecast: '+SPEC[t]['question']+' Target window '+stamp(z['start'][i])+' through '+
             stamp(z['end'][i])+' exclusive. Lookup cutoff '+stamp(z['times'][i])+'.\n'
             'Initial forecast '+show(z['p'],i)+'. A first lookup would change the decision. '
             'New probabilities '+show(first['p'],i)+'. First result from '+d['issuer']+': '+
             clean(d['title'])+'. Published '+stamp(d['ts'])+'. Evidence only: '+clean(part)[:680]+'\n')
        notes=' '.join(description(topics(t,s)[a['j']]) for a in clues[:5])
        task=('Choose an independent public report that could expose an error in this revision. '
             'Do not request the same issuer. A forecast must cover the specified future window. '
             'An observed value must already be public by the cutoff. You may ask about a different topic. ')
        advice=('These earlier checks helped to verify a revision in settled decisions: '+clean(notes)+'. '
             if clues else 'No earlier second question improved both measured criteria. ')
        data[str(i)]={'open':intro+task+VETO+FINISH,'lessons':intro+advice+task+VETO+FINISH}
    return data


def generated(s):return BASE/s/'challenge.json'


def spec(s):return dict(cfg=config(s),policy=sha(receipt(s)),writer=sha(Path(value_seek.__file__)))


def submit(s,physical):
    write(generated(s),spec(s),{t:jobs(t,s)for t in TASKS},physical)


@lru_cache(3)
def lookup(s):
    work,index=request({t:jobs(t,s)for t in TASKS})
    r=read(generated(s))
    assert r['spec']==spec(s)and r['mapping']==index and set(work)==set(r['checked'])
    assert digest(r['checked'])==r['identity']
    for k,raw in r['results'].items():assert w.decode(raw)==tuple(r['checked'][k])
    return {t:{int(i):{tag:tuple(r['checked'][k])for tag,k in rows.items()}for i,rows in values.items()}
            for t,values in index.items()}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    p.add_argument('job',choices=('learn','write'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='learn':build(a.stage)
    else:submit(a.stage,a.physical)

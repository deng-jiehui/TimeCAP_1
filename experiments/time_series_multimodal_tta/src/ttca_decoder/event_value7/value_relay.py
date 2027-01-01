"""Replicated question value. Compare out-of-period value under local and independently learned response models."""
from value_transfer import (SEED,SEEDS,TASKS,BASE,OUT,Path,read,sha,digest,publish,table,np,Counter,
       monotonic,utc,ArgumentParser,lru_cache,training,SPEC,effects,stamp,MIN,defaultdict)
from value_contracts import (posterior,condition,phases,DEPLOY,EPS)
from value_scrutiny import (Model,SYSTEM,LIMIT,REVISION,flock,LOCK_EX,LOCK_NB,ExitStack,
            hardware,write,request,w,VETO,FINISH,clean)
from value_data import stats,vote,CACHE
from value_last import limit
from value_seek import permutations
import value_transfer,value_seek

ROOT=BASE/'replicate'
SOURCES=('domestic','peers','common')
TITLE='source_title'
STATE=CACHE/'replication'
WRITES=('subject','experienced')
BROAD=('explore','evolve','randomized')


def record_ids(d,m):
    # A source type by itself is insufficient. Separate each issuing entity.
    groups=defaultdict(list)
    for j,(g,name,i)in enumerate(zip(m['family'],d['issuer'],d['i'],strict=True)):
        if g:groups[str(g),str(name)].append(j)
    return groups


def newest(d,items,n):
    positions=np.full(n,-1,int)
    for j in sorted(items,key=lambda j:(d['time'][j],d['key'][j],d['body'][j])):
        positions[d['i'][j]]=j
    return positions


def metrics(z,ix,y,p,a,signal):
    delta=np.where((np.abs(signal)>EPS),signal,0.)
    q=condition(p,delta)
    pred=(z['off'][:,ix]+z['slope'][:,ix]*q).argmax(-1)
    old=stats(y,a,p)[:,0]
    now=stats(y,pred,q)[:,0]
    k=q.shape[-1]
    actual=np.eye(k)[y]
    gain=.5*np.mean(np.sum((actual-p)**2-(actual-q)**2,axis=-1),axis=0)
    correct=vote(pred,k)==y
    before=vote(a,k)==y
    g=float(gain.sum())
    f=float((now-old).mean())
    return dict(proper=g,score=f,by_seed=(now-old).tolist(),fixes=int((~before&correct).sum()),
                 harms=int((before&~correct).sum()),benefit=float(gain[gain>0].sum()),
                 risk=float(-gain[gain<0].sum()),n=len(y),used=int(np.any(delta!=0.,axis=-1).sum()))


def evaluate(t,s,stage):
    z,a,defs,d,m=effects(t,stage)
    cutoff=limit(t,s)
    ix=z['end']<cutoff
    assert not ix.any()or max(z['end'][ix])<cutoff
    y=training(t)[z['ix'][ix]]
    truth=dict(true=y,random=np.random.default_rng(SEED).permutation(y))
    p=z['p'][:,ix];before=z['pred'][:,ix]
    group=record_ids(d,m)
    results=[]
    for (g,source),indexes in sorted(group.items()):
        pos=newest(d,indexes,len(ix))[ix]
        ok=pos>=0
        if ok.sum()<MIN:continue
        j=pos[ok][0]
        name=str(d['name'][j])
        views={}
        for view in SOURCES:
            signal=np.where(ok[:,None],m[view][pos],0.)
            if np.any(signal):
                views[view]={k:metrics(z,ix,v,p,before,signal)for k,v in truth.items()}
        if 'domestic'not in views:continue
        results.append(dict(key=[g,source],title=name,support=int(ok.sum()),n=len(y),views=views))
    return dict(rows=results,n=len(y),cutoff=cutoff,end=int(z['end'][ix].max()),
               ids=digest(z['ids'][ix].tolist()),stage=stage)


def price(item,version):
    label='random' if version=='shuffled'else 'true'
    required=SOURCES if version!='local'else ('domestic',)
    views=[item['views'][k][label]for k in required if k in item['views']]
    f=min(r['score']for r in views)
    g=min(r['proper']/r['n']for r in views)
    # Stop is explicitly in the objective at zero. No fitting on outcomes of the upcoming period.
    if version=='score':return max(f,0.)
    if version=='brier':return max(g,0.)
    if version=='only_transfer'and len(views)<len(SOURCES):return 0.
    return max(g,0.)if f>0.else 0.


def proposals(rows):
    keys=set(tuple(r['key'])for r in rows[0]['rows'])
    for part in rows[1:]:keys.intersection_update(tuple(r['key'])for r in part['rows'])
    results=[]
    for g in sorted(keys):
        batch=[next(d for d in q['rows']if tuple(d['key'])==g)for q in rows]
        value={v:min(price(d,v)for d in batch)for v in
                ('replicated','shuffled','local','score','brier','only_transfer')}
        results.append(dict(key=list(g),title=batch[-1]['title'],values=value,prior=batch))
    return results


def note(s):return ROOT/s/'experience.json'


def settings(s):
    return dict(code=sha(Path(__file__)),reader=sha(Path(value_transfer.__file__)),
         inputs=[sha(stamp(q))for q in phases(s)],seeds=list(SEEDS),seed=SEED,stage=s,
         sources=list(SOURCES),minimum=MIN)


def learn(s):
    tic=monotonic();dest=note(s);cfg=settings(s)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    records={};ledger=[]
    for t in TASKS:
        parts=[evaluate(t,s,stage)for stage in phases(s)]
        result=proposals(parts)
        for j,d in enumerate(result):
            ledger.append(dict(task=t,index=j,family=d['key'][0],issuer=d['key'][1],title=d['title'],**d['values']))
        records[t]=dict(stages=parts,topics=result)
        print(utc(),t,len(result),'proposals',sum(x['values']['replicated']>0. for x in result),'retained')
    publish(dest,dict(spec=cfg,records=records,inventory=table(dest.with_suffix('.csv'),ledger),
               checksum=digest(records),utc=utc(),seconds=monotonic()-tic))


@lru_cache(3)
def experiments(s):
    body=read(note(s));assert body['spec']==settings(s)and body['checksum']==digest(body['records'])
    return body['records']


def topics(t,s):return experiments(s)[t]['topics']


def description(d):
    return d['key'][1]+' | '+d['key'][0]+' | '+d['title']


def report(d):
    turns=[]
    for past in d['prior']:
        values=[v['true']for k,v in past['views'].items()if k in SOURCES]
        n=values[0]['n']
        def span(k):
            a=[v[k]for v in values]
            return format(min(a),'.3f')+' to '+format(max(a),'.3f')
        turns.append('Lookups '+str(n)+', hits '+str(past['support'])+
           ', net Brier savings '+span('proper')+', macro-F1 change '+span('score')+'.')
    return ' '.join(turns)


def judge(s,t,item,reverse):
    labels=['A plausible direct or closely linked mechanism.','An indirect or weak connection.']
    if reverse:labels=labels[::-1]
    return ('Question: '+SPEC[t]['question']+'\nWhich classification describes the potential connection of '
         'this additional public observation to the forecast? Account for the exact target, geography, '
         'and horizon. Investigate different hypotheses independently of their measured scores. '
         'A positive past score alone does not establish a connection. '
         'Information already available: '+', '.join(regular(t))+'.\nAvailable issue: '+clean(description(item))+
         '.\nA: '+labels[0]+' B: '+labels[1]+' C: No plausible connection. Reply only A, B, or C.')


@lru_cache(7)
def regular(t):
    from value_data import fixed
    return fixed(t)


def review(s):
    jobs={};index={}
    for t in TASKS:
        index[t]={}
        for j,d in enumerate(topics(t,s)):
            pair=[]
            for reverse in (False,True):
                text=judge(s,t,d,reverse)
                key=Model.key(text,3)
                assert jobs.setdefault(key,(text,3))==(text,3)
                pair.append(key)
            index[t][str(j)]=pair
    return jobs,index


def archive(s):return ROOT/s/'relevance.json'


def config(s):
    return dict(base=settings(s),memory=sha(note(s)),seed=SEED,temperature=0.,top_p=1.,
            limit=LIMIT,system=SYSTEM,revision=REVISION,language=sha(Path(value_seek.__file__)))


def classify(s,physical):
    f=archive(s);tic=monotonic()
    work,index=review(s)
    if f.exists():
        assert read(f)['spec']==config(s)and read(f)['index']==index
        return
    assert not (OUT/'frozen.json').exists()
    STATE.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        locker=stack.enter_context((STATE/'judge.lock').open('a+'))
        flock(locker,LOCK_EX|LOCK_NB)
        # Ustc physical 0/1 correspond to logical 2/3. The loader verifies UUID and 3090 before allocation.
        hardware(physical)
        m=Model(STATE/'review.sqlite',physical)
        stack.callback(m.close)
        replies=dict(m.run('relevance',list(work.values())))
        assert set(replies)==set(work)
        publish(f,dict(spec=config(s),index=index,values=replies,digest=digest(replies),
                    device=m.device,utc=utc(),seconds=monotonic()-tic))


@lru_cache(3)
def opinions(s):
    records=read(archive(s))
    work,index=review(s)
    assert records['spec']==config(s)and index==records['index']and digest(records['values'])==records['digest']
    out={}
    for t,items in index.items():
        rows=[]
        for j in range(len(items)):
            i,k=items[str(j)]
            a,b=np.array(records['values'][i]),np.array(records['values'][k])[[1,0,2]]
            np.testing.assert_allclose([a.sum(),b.sum()],1.)
            p=.5*(a+b)
            rows.append(dict(related=bool(p.argmax()!=2),direct=bool(p.argmax()==0),
                     controlled=bool(a.argmax()==b.argmax()==0),mean=p.tolist()))
        out[t]=rows
    return out


def priority(d,e,what='replicated',filter_='related'):
    if filter_=='any':return d['values'][what]
    if filter_=='weighted':return d['values'][what]*e['mean'][0]
    return d['values'][what]*float(e[filter_])


def inventory(t,s):
    d=topics(t,s);rank=opinions(s)[t]
    output={}
    problem='Question: '+SPEC[t]['question']+'\nInformation already used: '+', '.join(regular(t))+'. '
    for j,obj in enumerate(d):
        name=clean(description(obj))
        base=problem+'One candidate source of new evidence: '+name+'. '
        aim=('Write a search to retrieve a current observation in this subject. Include the name '
                   'of the product or issuer where useful. ')
        output[str(j)]=dict(subject=base+aim+VETO+FINISH,experienced=base+report(obj)+' '+aim+VETO+FINISH)
    for i,j in permutations(range(len(SPEC[t]['classes'])),2):
        label=SPEC[t]['classes']
        pre=problem+'Forecast now leans toward "'+label[i]+'". Close alternative: "'+label[j]+'". '
        goal=('Choose any useful search subject, including new developments outside the suggestions. '
             'Search for a concrete dated observation that might change the decision. ')
        q={'explore':pre+goal+VETO+FINISH}
        for style,tag in [('replicated','evolve'),('shuffled','randomized')]:
            order=sorted(range(len(d)),key=lambda k:-priority(d[k],rank[k],style))
            items=[d[k]for k in order if priority(d[k],rank[k],style)>0.]
            advice=('In earlier trials, the following questions helped both calibration and classification '
                    'in a replay with independent reading models. These clues are tentative. '+
                    ' / '.join(clean(description(item))for item in items)+'. ')if items else 'No past question qualified. '
            q[tag]=pre+advice+goal+VETO+FINISH
        output[str(i)+'v'+str(j)]=q
    return output


def written(s):return ROOT/s/'wording.json'


def spec(s):return dict(config=config(s),feedback=sha(archive(s)))


def generate(s,physical):
    write(written(s),spec(s),{t:inventory(t,s)for t in TASKS},physical)


@lru_cache(3)
def decoded(s):
    work,index=request({t:inventory(t,s)for t in TASKS})
    r=read(written(s))
    assert r['spec']==spec(s)and r['mapping']==index and set(work)==set(r['checked'])and digest(r['checked'])==r['identity']
    for k,raw in r['results'].items():assert w.decode(raw)==tuple(r['checked'][k])
    return {t:{j:{tag:tuple(r['checked'][k])for tag,k in row.items()}for j,row in items.items()}
           for t,items in index.items()}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    p.add_argument('job',choices=('learn','judge','write'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='learn':learn(a.stage)
    else:
        assert a.physical in (0,1)
        (classify if a.job=='judge'else generate)(a.stage,a.physical)

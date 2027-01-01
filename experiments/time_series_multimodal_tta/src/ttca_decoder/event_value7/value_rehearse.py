"""Estimate pre-search opportunity and post-search permissions on settled forecasts only."""
from value_skills import (TASKS,OUT,Path,SEED,SEEDS,SETUP,shelf,SPEC,MIN,REG,BOUND,READINGS,EPS,
      state,limit,training,posterior,metrics,brier,logits,vote,stats,softmax,payload,flag,
      np,Counter,defaultdict,digest,sha,read,utc,monotonic,publish,table,ArgumentParser,lru_cache)
from value_assimilate import previous
from value_seek import write,request,w,REVISION,LIMIT,clean,FINISH,SYSTEM
from value_discover import regular
from itertools import permutations
import value_seek,value_skills

ROOT=OUT/'discovery/preference'
MIN_STATE=12
MIX=.5
PHASES=('cal','review')
ATTR=('open','catalogue','lesson','scrambled')


def current(z):
    utility=(z['off']+z['p']*z['slope']).mean(0)
    i,j=np.argsort(-utility,axis=-1,kind='stable')[:,:2].T
    return i,j


def move(p,delta,step=MIX):
    change=np.asarray(delta)*np.asarray(step)[...,None]
    changed=np.any(change!=0.,axis=-1)
    adjusted=softmax(np.log(np.maximum(p,EPS))+change,axis=-1)
    return np.where(changed[...,None],adjusted,p)


def role(z,delta):
    # Sign of the external answer on the pair currently closest to a decision.
    a,b=current(z);i=np.arange(len(a))
    return np.sign(delta[...,i,a]-delta[...,i,b]).astype(int)


def count(z,y,a,p,q,h):
    k=z['p'].shape[-1]
    before=vote(a,k)==y
    after=vote(h,k)==y
    f=(stats(y,h,q)-stats(y,a,p))[:,0]
    return dict(f=float(f.mean()),fix=int((~before&after).sum()),hurt=int((before&~after).sum()))


def record(z,ix,y,q,delta,role_,hit,identity):
    # Compare a signed update with keeping the exact original. Do not use signs to decide whether to issue.
    p=z['p'][:,ix]
    a=z['pred'][:,ix]
    q=q[:,ix]
    h=(z['off'][:,ix]+q*z['slope'][:,ix]).argmax(-1)
    active=np.any(p!=q,axis=(0,2))
    gain=np.mean(brier(p,y)-brier(q,y),0)
    d1=np.mean((q-p)*(np.eye(p.shape[-1])[y]-p),axis=(0,2))
    groups={}
    for sign in (1,-1):
        mask=active&(role_[ix]==sign)
        same=np.where(mask[None,:,None],q,p)
        act=np.where(mask,h,a)
        c=count(z,y,a,p,same,act)
        n=int(mask.sum())
        groups[str(sign)]=dict(n=n,b=float(gain[mask].sum()),first=float(d1[mask].sum()),
                       second=float(gain[mask]@gain[mask]),**c)
    return dict(n=len(y),active=int(active.sum()),observed=int(hit[ix].sum()),
          total=float(gain.sum()),identity=identity,split=groups,**count(z,y,a,p,q,h))


def day(t,s,part):
    end=limit(t,s)
    z=state(t,part)
    items=payload(t,part)
    ix=z['end']<end
    assert np.max(z['end'][ix])<end
    y=training(t)[z['ix'][ix]]
    digest_=digest(z['ids'][ix].tolist())
    feedback=[]
    for i,key in enumerate(items['keys']):
        a=items['effect'][i]
        fields=[]
        for v in a.mean(0):
            mode=role(z,v)
            fields.append(record(z,ix,y,move(z['p'],v),v,mode,items['reports'][i],digest_))
        feedback.append(fields)
    return dict(last=int(np.max(z['end'][ix])),limit=end,n=len(y),eligible=bool(len(np.unique(y))>1),
             stage=part,identity=digest_,feedback=feedback)


def earn(row,tag):
    if tag=='strong'and row['f']<0.:return 0.
    if tag=='safe'and row['hurt']>row['fix']:return 0.
    if row['n']<MIN_STATE or row['b']<=0.:return 0.
    return row['b']*row['n']/(MIN_STATE+row['n'])


def schedule(rows,rule='strong'):
    if not rows:return dict(gain=0.,direction=[0.,0.])
    if rule=='combined':
        g=max(0.,min(row['total']/row['n']if row['f']>0. else 0. for row in rows))
        return dict(gain=g,direction=[g,g])
    support=[]
    for k in ['-1','1']:
        support.append(min(earn(row['split'][k],rule)/row['n']for row in rows))
    return dict(gain=sum(support),direction=support)


def training_policy(t,s):
    partitions=[day(t,s,part)for part in previous(s)if part!='early']
    assert len(partitions)>0
    n=sum(q['n']for q in partitions)
    eligible=all(q['eligible']for q in partitions)
    cutoff=limit(t,s)
    goals=[]
    for i,key in enumerate(shelf(t)):
        # A future-only title may not be used even when the receipt had already been archived offline.
        known=all(q['feedback'][i][0]['observed']>0 for q in partitions)
        report=[]
        for j,view in enumerate(READINGS):
            rows=[q['feedback'][i][j]for q in partitions]
            prices={tag:schedule(rows if eligible and known else [],tag)for tag in
                     ('plain','safe','strong','combined')}
            report.append(dict(reader=view,prices=prices,evidence=rows))
        goals.append(dict(id=i,known=known,key=list(key)if known else [],readers=report))
    return dict(plans=goals,n=n,last=max(q['last']for q in partitions),eligible=eligible,cut=cutoff,
            parts=[{k:v for k,v in q.items()if k!='feedback'}for q in partitions])


def report(s):return ROOT/s/'briefs.json'


def configuration(s):
    return dict(code=sha(Path(__file__)),costs=sha(Path(value_skills.__file__)),seed=SEED,seeds=list(SEEDS),
             cap=BOUND,step=MIX,minimum=MIN_STATE,prior=[sha(flag(p))for p in previous(s)if p!='early'])


def calculate(s):
    cfg=configuration(s);path=report(s);start=monotonic()
    if path.exists():
        assert read(path)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    policies={t:training_policy(t,s)for t in TASKS}
    ranks=[]
    for t,item in policies.items():
        for d in item['plans']:
            if not d['known']:continue
            for r in d['readers']:
                g={k:v['gain']for k,v in r['prices'].items()}
                ranks.append(dict(task=t,index=d['id'],name=d['key'][1],title=d['key'][2],reading=r['reader'],
                   **g))
        print(utc(),t,item['n'],item['eligible'],sum(r['task']==t and r['strong']>0. for r in ranks))
    publish(path,dict(spec=cfg,tasks=policies,digest=digest(policies),csv=table(path.with_suffix('.csv'),ranks),
                 utc=utc(),seconds=monotonic()-start))


@lru_cache(14)
def practices(t,s):
    raw=read(report(s))
    assert raw['spec']==configuration(s)and raw['digest']==digest(raw['tasks'])
    d=raw['tasks'][t]
    assert d['last']<d['cut']==limit(t,s)
    return d


def improve(t,s):
    d=practices(t,s)
    entries=[q for q in d['plans']if q['known']]
    best={q['id']:max(q['readers'],key=lambda r:r['prices']['strong']['gain'])for q in entries}
    facts=[]
    for q in entries:
        r=best[q['id']]
        x=r['prices']['strong'];signs=x['direction']
        old=[part['split'][key] for part in r['evidence']for j,key in enumerate(['-1','1'])if signs[j]>0.]
        fix=sum(p['fix']for p in old);hurt=sum(p['hurt']for p in old)
        advice=('/'.join(label for j,label in enumerate(['contradictions','confirmation'])if signs[j]>0.)
                +f' improved probability scores, {fix} fixes vs {hurt} new errors') if old else 'no reliable benefit'
        facts.append((x['gain'],clean(q['key'][2]),advice))
    facts=sorted(facts,key=lambda a:a[1])
    bad=[x[2]for x in facts]
    scrambled=np.random.default_rng(SEED).permutation(bad).tolist()
    def describe(each):
        return '\n'.join(title+((' : '+each[i])if each else '') for i,(_,title,_)in enumerate(facts))
    return dict(open='',catalogue=describe(None),lesson=describe(bad),scrambled=describe(scrambled))


def prompts(t,s):
    prior=improve(t,s)
    options=SPEC[t]['classes'];out={}
    for a,b in permutations(range(len(options)),2):
        base=('Forecast: '+SPEC[t]['question']+' Standing forecast: '+options[a]+'. Main alternative: '+
          options[b]+'. Routine sources: '+', '.join(regular(t))+'. ')
        jobs={}
        for k,hint in prior.items():
            feed='The archive includes the following sources. '+(
                  'Feedback is from earlier settled forecasts. It can be spurious. 'if k not in ('open','catalogue')else '')
            desc=feed+'\n'+hint+'\n'if hint else ''
            goal=('What new public evidence could help decide between them? You can write any search query. '
             'Prefer an independent relevant observation. You can keep the current forecast by returning STOP.')
            jobs[k]=base+desc+goal+FINISH
        out[str(a)+'v'+str(b)]=jobs
    return out


def questions(s):return {t:prompts(t,s)for t in TASKS}
def answers(s):return ROOT/s/'searches.json'


def cfg(s):
    return dict(info=sha(report(s)),seed=SEED,model=REVISION,temperature=0.,top_p=1.,tokens=LIMIT,
                system=digest(SYSTEM),tool=sha(Path(value_seek.__file__)),program=sha(Path(__file__)))


def responses(s):
    jobs,mapping=request(questions(s));ref=read(answers(s))
    assert ref['spec']==cfg(s)and ref['mapping']==mapping and set(jobs)==set(ref['results'])
    assert ref['identity']==digest(ref['checked'])
    assert all(tuple(ref['checked'][k])==w.decode(v)for k,v in ref['results'].items())
    return {t:{pair:{k:ref['checked'][u]for k,u in options.items()}for pair,options in m.items()}
               for t,m in mapping.items()}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    p.add_argument('command',choices=('learn','write','audit'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.command=='learn':calculate(a.stage)
    elif a.command=='write':
        # Physical 0 or 1 maps to CUDA 2 or 3. write verifies card identity and RTX 3090 before loading.
        write(answers(a.stage),cfg(a.stage),questions(a.stage),a.physical)
    else:
        for t,options in responses(a.stage).items():print(t,next(iter(options.values())))

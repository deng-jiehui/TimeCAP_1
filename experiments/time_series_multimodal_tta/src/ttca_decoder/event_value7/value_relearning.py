"""Teach the searcher the settled cost of discarding a useful question. No present outcome or bulletin."""
from value_timecredit import (SEED,SEEDS,TASKS,BASE,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,monotonic,utc,
       lru_cache,ArgumentParser,topics,DEPLOY,slot,token,VERSION,opinions,record_ids,newest,effects,training,
       mark,pick,result,limit,context,policy,phases,EPS,PERIODS,prices,semantic,PARENT,log,
       credit,history,SPEC,description,permission,TRIAL as SOURCE)
from value_relay import (SYSTEM,REVISION,LIMIT,Model,hardware,STATE,flock,LOCK_EX,LOCK_NB,ExitStack,clean,
     regular,archive,write,w,VETO,FINISH)
from value_data import vote,stats
from value_stress import memory
import value_timecredit,value_relay,value_robust,value_stress

TARGET=BASE/'lessons'
TREATMENT=('prior','experience','shuffled')
DIRECTION=('same','opposite')


def record(t,s):return TARGET/s/(t+'.json')


def lessons(t,s,phase):
    z,_,_,d,m=effects(t,phase)
    members=record_ids(d,m)
    stop=min(limit(t,s),limit(t,'cal')if phase=='fit'else limit(t,s))
    use=z['end']<stop
    y=training(t)[z['ix'][use]]
    pos=np.column_stack([newest(d,members[tuple(item['key'])],len(use))[use]for item in topics(t,s)])
    valid=pos>=0
    shift=np.where(valid[:,:,None],m['domestic'][pos],0.)
    p=z['p'][:,use].mean(0)
    # A separate incentive: predicted mass on the eventual outcome relative to the unedited classifier.
    target=np.eye(p.shape[-1])[y]
    rows=[]
    for j in range(len(topics(t,s))):
        u=shift[:,j]
        val=(target-p)*u
        preference=np.array([val[:,c].sum()for c in range(p.shape[-1])])
        rows.append(dict(complete=bool(len(np.unique(y))==p.shape[-1]),
                    opportunities=len(y),seen=int(valid[:,j].sum()),class_adjustment=preference.tolist(),
                    end=int(z['end'][use].max()),cut=int(stop)))
    return rows


def profile(t,s):
    info,ok=history(t,s)
    substitutions=memory(t,s)
    parts=[lessons(t,s,part)for part in phases(s)]
    summary=[]
    for j,rec in enumerate(topics(t,s)):
        known=[a[j]for a in parts]
        eligible=bool(ok and all(q['complete']for q in known))
        if not eligible:
            summary.append(dict(eligible=False))
            continue
        grades=[r['views']['domestic']['true']for r in rec['prior']]
        assert len(grades)==len(parts)and all(u['end']<u['cut']for u in known)
        proper=float(info['domestic_proper'][:,j].sum())
        np.testing.assert_allclose(proper,sum(row['proper']for row in grades),atol=1.e-7)
        row=dict(eligible=True,n=sum(d['opportunities']for d in known),seen=sum(d['seen']for d in known),
             fixed=sum(x['fixes']for x in grades),hurt=sum(x['harms']for x in grades),
             f1=np.mean([q['score']for q in grades]).item(),gain=proper,
             alignment=info['domestic_full'][:,j].tolist(),older=float(substitutions['dated'][1,:,j].sum()),
             masked=float(substitutions['fixed'][1,:,j].sum()),
             prediction=np.sum([d['class_adjustment']for d in known],0).tolist())
        summary.append(row)
    perm=np.random.default_rng(SEED).permutation(len(summary))
    return dict(valid=summary,permuted=perm.tolist(),prior=opinions(s)[t])


def fields(t,s):return dict(inputs=sha(log(t,s)),source=sha(mark(SOURCE,s)),old=sha(archive(s)),seed=SEED,
                   temporal=sha(Path(value_robust.__file__)),program=sha(Path(__file__)),task=t)


@lru_cache(14)
def responses(t,s):
    dest=record(t,s);cfg=fields(t,s)
    if not dest.exists():
        assert not (OUT/'frozen.json').exists()
        tic=monotonic()
        q=profile(t,s)
        publish(dest,dict(spec=cfg,examples=q,hash=digest(q),utc=utc(),seconds=monotonic()-tic))
    ref=read(dest)
    assert ref['spec']==cfg and ref['hash']==digest(ref['examples'])
    return ref['examples']


def lesson(t,s,j,style):
    if style=='prior':return ''
    x=responses(t,s)
    i=x['permuted'][j]if style=='shuffled'else j
    v=x['valid'][i]
    if not v['eligible']:return 'No balanced outcome history available.'
    before=x['prior'][j]
    block=', '.join(format(u,'+.2f')for u in v['alignment'])
    c=SPEC[t]['classes']
    outcome=', '.join(label+' '+format(d,'+.2f')for label,d in zip(c,v['prediction']))
    last='discarded'if not before['related']else 'kept'
    return (f'Our previous screening {last} this topic. When replayed on earlier, resolved decisions, '
          f'it returned evidence {v["seen"]}/{v["n"]} times. Total Brier loss saved vs no change '
          f'{v["gain"]:+.3f}, vs masked observations {v["masked"]:+.3f}, vs an older bulletin {v["older"]:+.3f}. '
          f'Macro F1 change {100*v["f1"]:+.2f} points. Fixed {v["fixed"]}, harmed {v["hurt"]}. '
          'Incremental log score slopes over successive periods: '+block+'. Contributions: '+outcome+
          '. Positive means helpful. Consider the evidence as a whole. These outcomes may be coincidental.')


def prompt(t,s,j,variant,reverse):
    item=topics(t,s)[j]
    options=['Keep this search topic available.','Decline it and keep the initial forecast.']
    if reverse:options.reverse()
    text=('Forecast: '+SPEC[t]['question']+'\nExisting evidence: '+', '.join(regular(t))+
        '.\nCandidate additional public report: '+clean(description(item))+'.\n'+lesson(t,s,j,variant)+
        '\nJudge whether a NEW observation of this kind can reveal an error in the forecast. News from a '
        'related object may be informative if there is a credible mechanism. Treat pure coincidences as '
        'unhelpful. A new report is used only if the outcome model can act on it. Do not predict the class.\n'
        'A: '+options[0]+' B: '+options[1]+' Reply only A or B.')
    return text


def jobs(s):
    work={};index={}
    for t in TASKS:
        rows=[]
        for j,_ in enumerate(topics(t,s)):
            variants={}
            for style in TREATMENT:
                pair=[]
                for reverse in (False,True):
                    text=prompt(t,s,j,style,reverse)
                    h=Model.key(text,2)
                    assert work.setdefault(h,(text,2))==(text,2)
                    pair.append(h)
                variants[style]=pair
            rows.append(variants)
        index[t]=rows
    return work,index


def answers(s):return TARGET/s/'feedback.json'


def config(s):
    return dict(archive=[sha(record(t,s))for t in TASKS],code=sha(Path(__file__)),model=REVISION,system=SYSTEM,
          seed=SEED,temperature=0,top_p=1.,tokens=LIMIT,methods=list(TREATMENT),order=list(DIRECTION))


def submit(s,physical):
    tic=monotonic()
    work,index=jobs(s)
    dest=answers(s)
    cfg=config(s)
    if dest.exists():
        assert read(dest)['spec']==cfg and read(dest)['index']==index
        return
    assert not (OUT/'frozen.json').exists()
    with ExitStack()as stack:
        locker=stack.enter_context((STATE/'judge.lock').open('a+'))
        flock(locker,LOCK_EX|LOCK_NB)
        # Physical 0/1 are mapped to logical 2/3 on ustc. Verify both the external and visible UUID before loading.
        hardware(physical)
        llm=Model(STATE/'review.sqlite',physical)
        stack.callback(llm.close)
        values=dict(llm.run('settled feedback',list(work.values())))
        assert set(values)==set(work)
        publish(dest,dict(spec=cfg,index=index,results=values,hash=digest(values),device=llm.device,
                         utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def outputs(s):
    data=read(answers(s));work,index=jobs(s)
    assert data['spec']==config(s) and index==data['index'] and data['hash']==digest(data['results'])
    assert set(work)==set(data['results'])
    total={}
    for t,rows in index.items():
        d=[]
        for row in rows:
            scores={}
            for label,(h,b)in row.items():
                scores[label]=[data['results'][h][0],data['results'][b][1]]
            d.append(scores)
        total[t]={k:np.array([entry[k]for entry in d])for k in TREATMENT}
    return total


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=DEPLOY)
    parser.add_argument('job',choices=('observe','judge'))
    parser.add_argument('--physical',type=int,choices=(0,1))
    a=parser.parse_args()
    if a.job=='observe':
        for t in TASKS:
            x=responses(t,a.stage)
            print(utc(),t,len(x['valid']),sum(d['eligible']for d in x['valid']))
    else:submit(a.stage,a.physical)

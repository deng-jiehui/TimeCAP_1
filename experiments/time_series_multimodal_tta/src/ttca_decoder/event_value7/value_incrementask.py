"""Daily questions written before retrieval. The automatic request trail is allowed, current returns are not."""
from value_incrementbook import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
    TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP,informative,STAMP,
    state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,
    entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,TOL,possible,ENOUGH,weights,amounts,
    HOME,SOURCES,PREPARED,OLDER,NEWER,ROLES,PAST,PRESENT,VIEWS,TRAINED,catalog,pay,pool,past,
    load_signals,target,profile,now,metadata)
from value_boundaryask import context,READY,IDLE,FIRST,WORDS,decode,rephrase,merge,verify,request,write,embed
from value_boundaryask import SYSTEM,REVISION,LIMIT,receipt,embeddings,signature,query,vi,storage,META
from value_boundarystream import MAIN,AUX,SPACE as ALTERNATIVE,restore
from value_anchorpath import expected,qu,led,sem,value_follow
from value_locate import names as slots
from unittest.mock import patch
import value_incrementbook,value_boundaryask,value_boundarystream,value_seek

ROOT=SPACE/'questions'
PROMPT='draft'
REPHRASE='keyword'
SLOTS=(0,1)
FILES=(TRAIN,CLOSE)
DISPLAY=6
GOAL=('Think about which external event could resolve a live uncertainty that the current forecast has '
 'not addressed. Past signals can be accidental and the prior may be strong. You get one search '
 'for a specific reported quantity or event in the historical archive. Examples are not live values. '
 'Choose your own topic and terms. You may depart from the examples. State a measurable indicator, '
 'time or aggregation and location or asset. Do not produce a prediction or a numeric outcome. '
 'If no new fact could plausibly help, answer STOP. Otherwise answer with one search topic, '
 '4 to 16 English words only.')


def trace(t,s):
    z=entrance(t,s);n=len(z['ids'])
    trail=[[]for _ in z['ids']];claims=qu.listed(t)[0]
    if s==TRAIN:
        orders=ledger(t)['request']
        steps=read(MATCHED.parent/(t+'.json'))['steps']
        for r in steps:
            for i in range(r['first'],r['last']+1):
                for j,key in enumerate(('name','extra')):
                    if orders[j,i]>=0:trail[i].append(r[key])
        day,override=orders[2:]
    else:
        assert s in PHASES
        # Explicitly use the separate receipt for a second confirmation call.
        trials=(sem.TRIAL,led.TRIAL,'stipulate');names=('automated','calendar','global_strict')
        from value_trials import result,pick
        first,day,override=(pick(result(k,t,s),a)['request'][0]for k,a in zip(trials,names))
        immediate=sem.topics(t,s);labels=slots(t,s)
        for i,j in enumerate(first):
            if j<0:continue
            source,k=labels[j].split('@')
            assert source=='exact'
            trail[i].append(' '.join(immediate[int(k)]['key']))
        m=read(value_follow.TARGET/s/(t+'.json'))['decisions']['complete']
        for r in m['steps']:
            if r['bill']:
                assert str(z['ids'][r['i']])==r['id']
                trail[r['i']].append(' '.join(immediate[m['summary']['preferred']]['key']))
    assert len(day)==len(override)==n
    for i in range(n):
        if day[i]>=0:trail[i].append('calendar '+str(led.SERVICE[day[i]]))
        if override[i]>=0:
            row=claims[override[i]]
            trail[i].append(row['kind']+' '+row['issuer'])
    return trail


def funds(a,reference=None):
    # Cross-period positive probability improvement and non-negative net fixes in each training period.
    out={}
    for flag in ('first','second'):
        x=reference if flag=='second'and reference is not None else a
        g=x['brier'].sum(0);n=x['net'].sum(0);size=x['active'].sum(0)
        out[flag]=dict(g=g,n=n,size=size)
    return np.logical_and.reduce([(v['g']>TOL)&(v['n']>=-EPSILON)&(v['size']>=ENOUGH)
                                  for v in out.values()])


def take(z,idx):return {k:v[idx]for k,v in z.items()}


@lru_cache(21)
def prices(t,background=PRIMARY,learned=False):
    a=past(t);out=[]
    for j in range(2 if learned else 1):
        use=a['phase']==j
        x={k:v[:,use]if k in ('p','pred','routine','initial','off','slope')else v[use]for k,v in a.items()}
        out.append(pay(x,x['x'],background==PRIOR))
    return out


def working(t,s,learned=False,background=PRIMARY):
    assert not learned or s in PHASES
    a=past(t);z=entrance(t,s);p=z['p'].mean(0)
    if not a:return np.zeros(len(p),bool),np.empty((len(p),0)),[]
    stages=prices(t,background,learned)
    history=a['end'][a['phase']<len(stages)]
    assert max(history)<min(z['times'])
    qualified=funds(*stages)
    scores=[]
    for v in stages:
        # Any item eligible on global evidence can be found. Context adjusts its ranking only.
        whole=bids(v,p,'global')
        nearby=bids(v,p,PURCHASE)
        scores.append(.5*(whole+nearby))
    score=np.sqrt(scores[0]*scores[1])if learned else scores[0]
    score[:,~qualified]=0.
    assert np.array_equal(score>0,np.broadcast_to(qualified,score.shape))
    return possible(z)&qualified.any(),score,stages


def display(meta,score):
    # Showcase a range of fact types, never a list of commands for the model.
    selected=[];groups=set()
    for j in np.argsort(-score,kind='stable'):
        if score[j]<=0:break
        name=tuple(meta[j]['group'])
        if name in groups:continue
        selected.append(int(j));groups.add(name)
        if len(selected)==DISPLAY:break
    return sorted(selected,key=lambda j:meta[j]['topic'])


def summarise(meta,j,h):
    return dict(index=j,subject=meta[j]['topic'],returns=[dict(
           brier=float(x['brier'][:,j].sum()),net=float(x['net'][:,j].sum()),
           corrections=int(x['active'][:,j].sum()))for x in h])


def show(items,sign=1):
    rows=[]
    for d in items:
        s=d['subject']
        if sign:
            s+=' | '+', then '.join('gain %+.2f net fixes %+.1f'%(sign*r['brier'],sign*r['net'])
                    for r in d['returns'])
        rows.append(s)
    return rows


def situations(t,s):
    enabled,costs,h=working(t,s)
    if not enabled.any():return {}
    info=trace(t,s);meta=catalog()[t];z=entrance(t,s)
    last=int(max(past(t)['end'][past(t)['phase']==0]))
    batch={}
    for i in np.flatnonzero(enabled):
        intro=context(t,z,i)
        keys=display(meta,costs[i])
        main=[*intro[:5],intro[6],'Already requested for this case: '+(', '.join(info[i])or 'nothing further')+'.',
             'These examples of other searches reduced past probability errors compared with keeping the forecast. '
             'Net fixes are corrected decisions minus spoiled ones. Numerical suffixes denote archive windows.']
        stimuli=[summarise(meta,j,h)for j in keys]
        assert last<z['times'][i]
        batch[str(i)]=dict(id=str(z['ids'][i]),cut=int(z['times'][i]),last=last,intro=main,examples=stimuli,
            prompt='\n'.join([*main,*show(stimuli),GOAL]),asked=info[i])
    return batch


def folder(s):return ROOT/s


def file(s,label):return folder(s)/(str(label)+'.json')


def spec(s):
    return dict(code=sha(Path(__file__)),phase=s,seed=SEED,seeds=list(SEEDS),training=sha(PREPARED),
         inventory=sha(SOURCES),intro=sha(MATCHED),reference=metadata(s),minimum=ENOUGH,
         components=[sha(Path(m.__file__))for m in
                    (value_incrementbook,value_boundaryask,value_boundarystream,value_seek)])


def plan(s):
    f=file(s,'conditions');cfg=spec(s);tic=monotonic()
    if f.exists():conditions(s);return
    entries={t:situations(t,s)for t in TASKS}
    publish(f,dict(spec=cfg,entries=entries,hash=digest(entries),seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,{t:len(v)for t,v in entries.items()})


@lru_cache(3)
def conditions(s):
    f=file(s,'conditions');m=read(f)
    assert m['spec']==spec(s)and m['hash']==digest(m['entries'])
    return m['entries']


def draft(s):
    return {t:{i:{FIRST:x['prompt']}for i,x in v.items()}for t,v in conditions(s).items()}


def rewrite(questions):
    return {t:{i:{arm:rephrase(t,r) for arm,r in proposals.items()if r['status']==READY}
            for i,proposals in group.items()}for t,group in questions.items()}


def submit(path,cfg,jobs,physical,alternate=False,exclude=None):
    if path.exists():verify(path,jobs,cfg);return
    required=set(request(jobs)[0])
    if exclude is not None:assert required.isdisjoint(request(exclude)[0])
    location,src,dst=(ALTERNATIVE,MAIN,AUX)if alternate else (value_seek.ARCHIVE,AUX,MAIN)
    copied=restore(dst,[src],required)
    print(utc(),path,len(required),'copied',copied,flush=True)
    # Separate request stores; backend checks physical RTX 3090 0/1 mapped to CUDA logical 2/3.
    with patch.multiple(value_seek,CACHE=dst,ARCHIVE=location):write(path,cfg,jobs,physical)
    verify(path,jobs,cfg)


def settings(header,jobs,config):
    return dict(context=sha(header),config=config,model=REVISION,seed=SEED,top_p=1.,temperature=0.,
           limit=LIMIT,system=digest(SYSTEM),queries=digest(jobs))


def schema(s,jobs):return settings(file(s,'conditions'),jobs,spec(s))


def parsed(groups):
    return {t:{i:{arm:decode(text)for arm,text in row.items()}for i,row in g.items()}for t,g in groups.items()}


def before(s):
    jobs=draft(s)
    return parsed(verify(file(s,PROMPT),jobs,schema(s,jobs)))


def raw(s):
    parents=before(s);jobs=rewrite(parents)
    return merge(parents,verify(file(s,REPHRASE),jobs,schema(s,jobs)))


def confirm(f,cfg,r):
    tic=monotonic()
    if f.exists():assert accepted(f,cfg)==r;return
    rows=[dict(task=t,index=int(i),arm=k,**x)for t,group in r.items()for i,g in group.items()for k,x in g.items()]
    assert rows
    publish(f,dict(sources=cfg,entries=r,hash=digest(r),table=table(f.with_suffix('.csv'),rows),
        utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(Counter((x['arm'],x['action'])for x in rows)))


def accepted(f,cfg):
    a=read(f)
    assert a['sources']==cfg and a['hash']==digest(a['entries'])and sha(f.with_suffix('.csv'))==a['table']
    return a['entries']


def signature_(s):
    return [sha(file(s,key))for key in ('conditions',PROMPT,REPHRASE)]


def label(s):return 'incremental_open_'+s


@lru_cache(3)
def questions(s):return accepted(file(s,'accepted'),signature_(s))


def run(s,step,physical):
    if step=='plan':plan(s)
    elif step==PROMPT:
        jobs=draft(s)
        compare=draft(CLOSE if s==TRAIN else TRAIN)if s in FILES else None
        submit(file(s,step),schema(s,jobs),jobs,physical,s==CLOSE,compare)
    elif step==REPHRASE:
        jobs=rewrite(before(s))
        submit(file(s,step),schema(s,jobs),jobs,physical)
    elif step=='seal':confirm(file(s,'accepted'),signature_(s),raw(s))
    elif step=='embed':embed(label(s),file(s,'accepted'),questions(s),physical)
    else:raise KeyError(step)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=(TRAIN,*PHASES))
    p.add_argument('step',choices=('plan',PROMPT,REPHRASE,'seal','embed'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();run(a.phase,a.step,a.physical)

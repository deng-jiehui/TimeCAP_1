"""Train-time revision of an external question using signed evidence from strictly earlier sessions.
Same planner, same question budget and old draft in every feedback intervention.
"""
from value_measurelines import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,ASSETS,PEER,SPEC,digest)
from value_topiccredit import (TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,REVISION,SYSTEM,LIMIT,
    evidence,split_times,fixed,interpret,uncorrelated,DESCRIPTION,frequency,design)
from value_topicmore import expansion,APPEND
from value_incrementask import request,submit,settings,verify
from value_replyloss import FIRST_PASS
import value_topiccredit,value_topicmore,value_incrementask,value_measurelines

HOME=ZONE/'contrast'
PLAN=HOME/'profile.json'
IDEAS=HOME/'revised.json'
MENU=HOME/'changes.json'
PREVIOUS='previous'
N=12
COMMAND=('Develop one NEW, concrete, searchable event topic for this study. Search happens later. '
  'Focus on a specific situation a new measurement might resolve. Distinguish an event from a reference '
  'to it and a change from its current level. You may suggest a different question from the earlier draft. '
  'Reply with the archive name, a colon and a topic of 2 to 8 English words. No field codes, calculations '
  'or explanations. Generating a candidate during training costs nothing. If none is supportable reply STOP.')
CLUES={CONTRACT:'pre-open or early or late activity and moves of ES and NQ',
    GROUP:'industry leadership relative to broad index, dispersion across 11 funds and their early or late moves',
    POINT:'earlier and later half-day amounts, probability, temperature and precipitation type, local vs region',
    WX:'actual past weather, intensity, wind and changes at the closest station and in the region',
    PAPER:'what a release, article or public notice discusses in words'}


def pre(t):
    entries,h=fields(t)
    z=combine(t)
    halves=split_times(z)
    g=[];support=[];times=[]
    for mask in halves:
        i=z['ix'][mask]
        np.testing.assert_equal(z['times'][mask],h['times'][i])
        assert (h['at'][i]<z['times'][mask,None]).all()
        scores,n=evidence(h['value'][i],z['p'][:,mask].mean(0),z['y'][mask])
        g.append(scores);support.append(n)
        times.append([int(z['times'][mask].min()),int(z['end'][mask].max()),len(i)])
    assert times[0][1]<times[1][0]and times[1][1]<min(prior(t,TRAIN)['times'])
    return dict(scores=np.stack(g,axis=1),n=np.stack(support,axis=1),times=times,entries=entries)


def describe(h,k,a,b,t,arm):
    if arm==PLAIN:return []
    y=h['scores'][:,:,b]-h['scores'][:,:,a]
    names=h['entries']
    positions=np.array([i for i,x in enumerate(names)if x['kind']==k and min(h['n'][i])>=MIN],int)
    if not len(positions):return []
    codes=[x['word']for x in names]
    assigned=uncorrelated(codes,positions,[t,k,'trade'])if arm==SHIFT else positions
    p=y[assigned]
    # Show indicators that agree across two prefixes. In a masked pair retain their identities, hide signs.
    weight=np.where(p[:,0]*p[:,1]>0,np.minimum(np.abs(p[:,0]),np.abs(p[:,1])),0.)
    keep=np.lexsort((positions,-np.abs(p.sum(1)),-weight))[:N]
    rows=[]
    for j in sorted(keep):
        name=names[positions[j]]['word']
        rows.append(name if arm==ABSENT else name+f' {p[j,0]:+.2f}/{p[j,1]:+.2f}')
    return rows


def allowed(t,slot):
    kinds=tuple(dict.fromkeys(r['kind']for r in fields(t)[0]))
    if slot['service']==OPEN:return kinds
    assert slot['service'] in kinds
    return [slot['service']]


def prompt(t,slot,old,h,arm):
    a,b=slot['a'],slot['b']
    classes=SPEC[t]['classes']
    opts=allowed(t,slot)
    parts=[SPEC[t]['question'],DESCRIPTION[frequency(t)],'Already known: '+', '.join(fixed(t)),
       f'Planning for "{classes[b]}" as opposed to "{classes[a]}".',
       'The draft was: '+(old['topic']or'no proposal')+'.']
    if arm in (TRUE,SHIFT):
        parts.append('Two previous periods of excess evidence after accounting for the existing prediction. '
         'A positive association means high readings favored the proposed outcome, negative readings its rival. '
         'These are noisy historical examples. Seek a distinction that held at both times.')
    for k in opts:
        parts.append(k+': '+PUBLIC[k]+' Available: '+CLUES[k]+'.')
        examples=describe(h,k,a,b,t,arm)
        if examples:parts.append('Example observables: '+', '.join(examples))
    return '\n'.join(parts+[COMMAND,'Valid archive names: '+', '.join(opts)])


@lru_cache(1)
def old():
    q={(i['t'],i['slot']):i for i in expansion()if i['arm']==PLAIN}
    for t in TASKS:
        for slot,r in design(t).items():
            x=q[t,int(slot)]
            assert all(x[k]==v for k,v in r.items())
    return q


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),fields=sha(folder(0)/'complete.json'),
        arms=list(ALL),old=sha(APPEND),eligibility=sha(FIRST_PASS),examples=N,
        dependencies=[sha(Path(m.__file__))for m in
              (value_topiccredit,value_topicmore,value_incrementask,value_measurelines)],
        revision=REVISION,temperature=0.,top_p=1.,limit=LIMIT,system=digest(SYSTEM))


@lru_cache(1)
def prepare():
    tic=monotonic()
    if not PLAN.exists():
        jobs={};meta={}
        for t in TASKS:
            slots=design(t)
            jobs[t]={}
            if not slots:continue
            h=pre(t)
            for i,r in slots.items():
                jobs[t][i]={k:prompt(t,r,old()[t,int(i)],h,k)for k in ALL}
            meta[t]=dict(times=h['times'],slots=slots,scores=h['scores'].tolist(),n=h['n'].tolist(),
                         fields=digest(h['entries']))
        publish(PLAN,dict(cfg=config(),meta=meta,jobs=jobs,checksum=digest([jobs,meta]),
            required=len(request(jobs)[0]),seconds=monotonic()-tic,utc=utc()))
    a=read(PLAN)
    assert a['cfg']==config()and a['checksum']==digest([a['jobs'],a['meta']])
    return a['jobs']


def write(path,parent,batch,spec,physical):
    cfg=settings(parent,batch,spec)
    if physical is not None:
        # The reader verifies RTX 3090 0/1, UUID, and visible logical 2/3 before constructing the model.
        submit(path,cfg,batch,physical)
    return verify(path,batch,cfg)


def propose(physical=None):
    return write(IDEAS,PLAN,prepare(),config(),physical)


def revisions():
    raw=propose()
    for t in TASKS:
        for key,slot in design(t).items():
            previous=old()[t,int(key)]
            for arm in (*ALL,PREVIOUS):
                answer=raw[t][key][arm]if arm in ALL else previous['raw']
                if arm==PREVIOUS:
                    status,k,text=(previous[q]for q in ('status','kind','topic'))
                else:status,k,text=interpret(answer,allowed(t,slot))
                yield dict(t=t,slot=int(key),arm=arm,**slot,answer=answer,status=status,kind=k,topic=text,
                         parent=previous['topic'],changed=text.lower()!=previous['topic'].lower()or k!=previous['kind'])


@lru_cache(1)
def menu():
    cfg=config()|dict(generated=sha(IDEAS),inputs=sha(PLAN))
    if not MENU.exists():
        tic=monotonic()
        rows=list(revisions())
        counts={k:dict(Counter(v['status']for v in rows if v['arm']==k))for k in (*ALL,PREVIOUS)}
        publish(MENU,dict(cfg=cfg,rows=rows,counts=counts,table=table(MENU.with_suffix('.csv'),rows),
             digest=digest(rows),seconds=monotonic()-tic,utc=utc()))
    a=read(MENU)
    assert a['cfg']==cfg and a['digest']==digest(a['rows'])and a['table']==sha(MENU.with_suffix('.csv'))
    return a['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('plan','write','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='plan':prepare();print(utc(),read(PLAN)['required'])
    if a.job=='write':propose(a.physical)
    if a.job=='seal':menu();print(utc(),read(MENU)['counts'])

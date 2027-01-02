"""Matched counterfactuals for writing with no experience or with reassigned historical outcomes."""
from value_daylessons import (np,Path,SEED,TASKS,defaultdict,sha,digest,read,publish,utc,ArgumentParser,
    PAID,HIDDEN,BASE,STUDY,FOUNDATION,WHOLE,FIXED,LATE,SCOPE,LANGUAGE,context,RULES,
    prepare,jobs_path,done_path,request,present,eligible,info,vocab,recalled,memory,stimulus,
    details,feedback,job,path)
from value_incrementask import submit,settings,verify
import value_daylessons,value_incrementask

UNAIDED='without_history'
RANDOM='shuffled_history'
PLACEBOS=(UNAIDED,RANDOM)


def grouping(x):
    a=x['returned'][WHOLE];b=x['returned'][FIXED]
    return (x['question']['status'],a['used'],b['used'],a['token']==b['token'])


def assign(h,rng):
    # Keep together the outcome and the two realized rewards. Never give a missing response a gain.
    groups=defaultdict(list)
    for j,r in enumerate(h):groups[grouping(r)].append(j)
    order=np.arange(len(h))
    for items in groups.values():
        ix=rng.permutation(items)
        order[ix]=np.roll(ix,1)
    assert sorted(order)==list(range(len(h)))
    return order


def substitute(a,b):
    assert grouping(a)==grouping(b)
    seen=a['returned'].copy()
    for k in (WHOLE,FIXED):seen[k]=seen[k]|{v:b['returned'][k][v]for v in ('gain','net')}
    return a|dict(truth=b['truth'],returned=seen)


def control(s):
    now=vocab(s);earlier=vocab(FOUNDATION)
    rng=np.random.default_rng(SEED)
    out={t:{}for t in TASKS}
    for t in TASKS:
        if t not in eligible():continue
        z=info(t,s);choices=recalled(t,s,now,earlier);before=memory()[t]
        at=assign(before,rng)
        assert max(x['available']for x in before)<z['times'].min()
        objects=[substitute(x,before[j])for x,j in zip(before,at,strict=True)]
        for i,uid in enumerate(z['ids']):
            group=[objects[j]for j in choices[i]]
            shuffled=[SCOPE]+[v for x in group for v in stimulus(t,x,PAID)]
            intro=context(t,z,i)
            out[t][str(uid)]={UNAIDED:'\n'.join(intro+[RULES]),
                 RANDOM:'\n'.join(shuffled+['Current case:']+intro+[LANGUAGE])}
    return out


def aux(s):return 'null_'+s
def file(s):return STUDY/s/'nulls.json'


def config(s):
    return details(s)|dict(placebos=list(PLACEBOS),primary=sha(jobs_path(BASE,job(s))),
          compiler=sha(Path(__file__)),parents_placebo=[sha(Path(m.__file__))for m in
             (value_daylessons,value_incrementask)])


def trim(proposals,other):
    taken,ids=request(other)
    _,order=request(proposals)
    pending={t:{i:{a:v for a,v in row.items()if order[t][i][a]not in taken}
            for i,row in g.items()}for t,g in proposals.items()}
    assert set(request(pending)[0]).isdisjoint(taken)
    return pending


def agenda(s):
    cfg=config(s)
    proposals=prepare(BASE,aux(s),cfg,lambda:control(s))
    f=read(jobs_path(BASE,job(s)));base=f['batch']
    assert f['spec']==details(s)and digest(base)==f['signature']
    pending=trim(proposals,base)
    print(s,len(request(proposals)[0]),'pending',len(request(pending)[0]),flush=True)
    return proposals,pending,base,settings(jobs_path(BASE,aux(s)),pending,cfg)


def merge(proposals,pending,base,completed,main):
    # Reuse overlapping prompts by exact key. Catch even identical texts appearing in two different tasks.
    known={}
    for q,d in ((base,main),(pending,completed)):
        _,ix=request(q)
        for t,g in ix.items():
            for i,row in g.items():
                for k,h in row.items():
                    raw=d[t][i][k]
                    assert known.setdefault(h,raw)==raw
    _,m=request(proposals)
    return {t:{i:{k:known[h]for k,h in row.items()}for i,row in group.items()}for t,group in m.items()}


def outcomes(s):
    f=file(s)
    cfg=config(s)|dict(original=sha(path(s)),control=sha(done_path(BASE,aux(s))))
    if not f.exists():
        proposed,pending,base,scope=agenda(s)
        own=feedback(s)
        history={t:{i:{k:v['raw']for k,v in row.items()}for i,row in g.items()}for t,g in own.items()}
        done=verify(done_path(BASE,aux(s)),pending,scope)
        v=present(merge(proposed,pending,base,done,history))
        publish(f,dict(cfg=cfg,rows=v,digest=digest(v),utc=utc()))
    r=read(f)
    assert r['cfg']==cfg and digest(r['rows'])==r['digest']
    return r['rows']


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=LATE)
    cli.add_argument('action',choices=('prepare','compute','finish'))
    cli.add_argument('--physical',type=int,choices=(0,1))
    v=cli.parse_args()
    if v.action=='finish':outcomes(v.stage)
    else:
        proposed,pending,other,spec=agenda(v.stage)
        if v.action=='compute':
            assert v.physical in (0,1)
            # Only physical 3090 0/1 -> logical 2/3, and a disjoint writer verified above.
            submit(done_path(BASE,aux(v.stage)),spec,pending,v.physical,True,other)

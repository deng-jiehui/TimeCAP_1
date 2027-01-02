"""What could earlier returns teach? Audit the demonstrations, issue gaps and real author changes before purchase."""
from value_clueteach import (np,Path,TASKS,SEEDS,SEED,sha,read,publish,table,digest,utc,ArgumentParser,
    Counter,prior,eligible,info,TURN,LATER,ACTUAL,CONCEAL,PLACEBO,INDEPENDENT,FIELD,PUBLIC,
    DECLINE,OUTCOME,decode,TASK,PROOF,assignments,episodes)
from value_clueactions import (recorded,finish,ONLY,MUTE,DEFAULT,action,SINGLE,DUAL,monotonic)
from value_cluetrial import BOTH,tag,STUDY,mark,data,config
import value_clueteach,value_clueactions,value_cluetrial

DONE=TASK/'exposure.json'
COMPARISONS=(CONCEAL,PLACEBO,INDEPENDENT)
RESOURCES=(ACTUAL,ONLY,MUTE,action(DEFAULT[0],SINGLE),action(DEFAULT[0],DUAL))


def earlier(z,d,h):
    np.testing.assert_equal(z['ids'],h['ids'])
    p=z['start']-z['times'];q=d['start']-d['times']
    assert min(p)>=0 and min(q)>=0
    choices=np.asarray([x['index']for x in h['history']],int)
    assert choices.shape==(len(p),2) and choices.min()>=0 and choices.max()<len(q)
    assert np.all(d['end'][choices]<z['times'][:,None])and np.all(choices[:,0]!=choices[:,1])
    return choices,q[choices]!=p[:,None]


def training(t,d,r):
    rows=[]
    np.testing.assert_equal(d['ids'],r['ids'])
    gap=d['start']-d['times']
    for k in RESOURCES:
        j=list(r['names']).index(k)
        for g in np.unique(gap):
            m=gap==g
            rows.append(dict(task=t,arm=k,lead_seconds=int(g),n=int(m.sum()),
                 active=int(r['active'][m,j].sum()),gain=float(r['brier'][m,j].sum()),
                 net=float(r['net'][m,j].sum())))
    return rows


def compare(a,b):
    meter=(a['status']==b['status']==FIELD)
    both=all(u['status']in (FIELD,PUBLIC)for u in (a,b))
    different=lambda k:int(a[k].strip().casefold()!=b[k].strip().casefold())
    i,j=map(different,('topic','phrase'))
    return dict(meter=int(meter),shared=int(both),code=meter*different('code'),
            orientation=int(meter and a['axis']!=b['axis']),status=int(a['status']!=b['status']),
            topic=i,terms=j,either=max(i,j),changed_pair=i*j,
            topic_common=i*both,terms_common=j*both,either_common=max(i,j)*both)


def evidence(g,who):
    pos=list(g['actions']).index
    a,b=pos(tag(ACTUAL,BOTH)),pos(tag(who,BOTH))
    hits=g['take']>=0
    shared=hits[:,a]&hits[:,b]
    same=(g['take'][:,a]==g['take'][:,b])&(g['news'][:,a]==g['news'][:,b])
    return shared,shared&~same


def audit_task(t,h,entries):
    d=prior(t,TURN);q=info(t,LATER)
    v=recorded(t,TURN);r=episodes(t);n=len(q['ids'])
    ix,bad=earlier(q,d,h)
    np.testing.assert_equal(d['ids'],[x['id']for x in r])
    g=data(STUDY,LATER,t,config)
    np.testing.assert_equal(g['ids'],q['ids'])
    raw=v['brier'][:,list(v['names']).index(ACTUAL)]
    seen=raw[ix]!=0
    shared=dict(task=t,n=n,occurrences=int(ix.size),unique=len(set(ix.ravel())),
       high=int(np.bincount(ix.ravel()).max()),wrong_lead=int(bad.sum()),
       at_least_one=int(bad.any(-1).sum()),different_both=int(bad.all(-1).sum()),
       neither_changes=int((~seen).all(-1).sum()),one_changes=int(seen.any(-1).sum()),
       matched_change=int((~bad&seen).any(-1).sum()))
    rows=[entries[str(uid)]for uid in g['ids']]
    changes=[]
    for who in COMPARISONS:
        pairs=[compare(v[ACTUAL],v[who])for v in rows]
        common,displaced=evidence(g,who)
        changes.append(dict(task=t,right=who,n=n,retrieved_both=int(common.sum()),
                indices_changed=int(displaced.sum()),**{k:sum(x[k]for x in pairs)for k in pairs[0]}))
    return shared,training(t,d,v),changes


def run():
    tic=monotonic()
    cfg=dict(seed=SEED,seeds=list(SEEDS),input=[sha(f)for f in (PROOF,OUTCOME,finish(TURN),mark(STUDY,LATER))],
         versions=[sha(Path(m.__file__))for m in (value_clueteach,value_clueactions,value_cluetrial)],
         script=sha(Path(__file__)),purpose='Training diagnostic, no later outcomes, no reader outputs for C.')
    if not DONE.exists():
        assignment=assignments();q=decode()
        reports={'examples':[],'training':[],'comparison':[]}
        for t in TASKS:
            if t not in eligible():continue
            s,r,c=audit_task(t,assignment[t],q[t])
            reports['examples'].append(s)
            reports['training'].extend(r);reports['comparison'].extend(c)
            print(t,s,flush=True)
        publish(DONE,dict(cfg=cfg,utc=utc(),seconds=monotonic()-tic,
              files={k:table(TASK/(k+'.csv'),v)for k,v in reports.items()}))
    h=read(DONE)
    assert h['cfg']==cfg and all(sha(TASK/(k+'.csv'))==v for k,v in h['files'].items())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args()
    run()

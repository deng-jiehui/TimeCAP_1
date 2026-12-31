"""Select only a common evidence strength on earlier calibration, then freeze every replay probability."""
from replay_data import (OUT, CACHE, FROZEN, SETUP, SEEDS, SEED, TASKS, PARTS, SPEC, data, policy_truth, read,
    sha, digest, utc, publish, ready, np, monotonic, Path, Engine, ArgumentParser, Counter, check, each,
    stats, save_npz, table, lru_cache, flock, LOCK_EX, LOCK_NB)
from replay_plan import (ARMS, AUTOMATIC, TARGET, INIT, ALT, MAIN, SHUFFLE, BASE, PLAN, GRID, key, earlier,
                         contract)
from replay_read import TEXT, TITLE, change, evidence, file
from replay_retrieve import actions_path, requests_path, choice_path, before
from decision_credit import coefficients
from collections import defaultdict

CAL=OUT/'calibration'
STRENGTH=CAL/'selected.json'
OUTPUT=OUT/'forecasts'
HISTORY=(AUTOMATIC,TARGET,MAIN)
CALARM={MAIN:'agent_calibrated',AUTOMATIC:'auto_calibrated',TARGET:'target_calibrated'}
FIXED=('agent_fixed','auto_fixed')
VERSION=sha(Path(__file__))


def receipts(s):
    assert s in PARTS[1:]
    choices=read(choice_path(s))
    assert choices['spec']['plan']==sha(PLAN) and choices['spec']['requests']==before(s)
    act=read(actions_path(s))
    assert act['spec']['choice']==sha(choice_path(s))
    sources=read(requests_path(s))
    assert sources['spec']['actions']==sha(actions_path(s))
    ev=evidence(s)
    assert ev['spec']['article']==sha(requests_path(s))
    return dict(plan=sha(PLAN),writer=sha(choice_path(s)),actions=sha(actions_path(s)),
                lookup=sha(requests_path(s)),evidence=sha(file(s)),code=VERSION)


@lru_cache(None)
def values(s):
    assert s in PARTS[1:]
    receipts(s)
    acts=read(actions_path(s))['rows']
    sources=read(requests_path(s))['rows']
    ev=evidence(s)
    groups=defaultdict(list)
    for (t,i),a,r,e in zip(each(s),acts,sources,ev['rows'],strict=True):
        assert a['id']==r['id']==e['id']==data(t,s)['ids'][i]
        assert i==r['i']==len(groups[t])
        assert t==r['task']
        groups[t].append((a,r,e))
    return groups,ev['raw']


def recipe(arm,b,route,hits):
    if arm==BASE:
        return '',TEXT
    if arm in (AUTOMATIC,TARGET,INIT,ALT):
        return arm,TEXT
    if arm in (MAIN,SHUFFLE,'other'):
        return route[arm][b],TEXT
    if arm in CALARM.values():
        base=next(k for k,v in CALARM.items() if v==arm)
        return recipe(base,b,route,hits)
    tag=route[MAIN][b]
    if arm=='agent_title':
        return tag,TITLE
    if arm=='auto_title':
        return AUTOMATIC,TITLE
    if arm=='auto_equal':
        return (AUTOMATIC if hits[tag]['article'] else ''),TEXT
    if arm=='agent_fallback':
        return (tag if hits[tag]['article'] else AUTOMATIC),TEXT
    if arm in FIXED:
        return (tag if arm==FIXED[0] else AUTOMATIC),TEXT
    raise ValueError(arm)


def effects(t,s,arms):
    groups,raw=values(s)
    p=data(t,s)['p']
    n=len(groups[t])
    delta=np.zeros((len(arms),*p.shape))
    extra={tag:np.full(delta.shape[:-1],'',dtype='<U64') for tag in ('article','hash','status','request','key')}
    for i,(a,r,e) in enumerate(groups[t]):
        for j,arm in enumerate(arms):
            for b in range(len(SEEDS)):
                tag,field=recipe(arm,b,a['choices'],r['hits'])
                if not tag:
                    extra['status'][j,b,i]='background' if arm==BASE else 'matched_skip'
                    continue
                hit=r['hits'][tag]
                h=e['keys'][tag].get(field)
                assert bool(h)==bool(hit['article'])
                assert not h or hit['published']<r['cut']
                extra['request'][j,b,i]=tag
                extra['status'][j,b,i]=hit['status']
                if not h:
                    continue
                extra['key'][j,b,i]=h
                extra['article'][j,b,i]=hit['article']
                extra['hash'][j,b,i]=hit['body']
                delta[j,b,i]=change(p[:,i],raw[h])[b]
    assert n==p.shape[1] and not np.any(delta[extra['key']==''])
    np.testing.assert_allclose(delta.sum(-1),0.,atol=1.e-10)
    return p,delta,extra


def decision(d,prob):
    # Replay the exact previous fixed decisions inside the rolling window. No update from other arms or dates.
    base=d['p']
    off,slope=coefficients(Engine(d['warm'],base),base)
    np.testing.assert_array_equal(d['pred'],(off+slope*base).argmax(-1))
    res=(off+slope*prob).argmax(-1)
    same=(prob==base).all(-1)
    prior=np.broadcast_to(d['pred'],res.shape)
    assert np.array_equal(res[same],prior[same])
    return res


def combine(base,delta,weights):
    post=base+np.asarray(weights)[:,None,None,None]*delta
    np.testing.assert_allclose(post.sum(-1),1.,atol=1.e-9,rtol=0)
    assert np.isfinite(post).all() and post.min()>-1.e-12
    return post


def calibrate():
    if STRENGTH.exists():
        return strengths()
    started=monotonic()
    spec=receipts('calibrate')
    assert not FROZEN.exists()
    scope=contract()['calibration_schedule']
    eligible=[t for t in TASKS if any(t in v for v in scope.values())]
    rows=[]
    observed={}
    for t in eligible:
        assert t in check()['qualify']
        d=data(t,'calibrate')
        base,delta,extra=effects(t,'calibrate',HISTORY)
        mass=np.concatenate([combine(base,delta,[w]*len(HISTORY))for w in GRID])
        votes=decision(d,mass)
        truth=policy_truth(t,'calibrate')
        result=stats(truth,votes.reshape(-1,len(truth)),mass.reshape(-1,len(truth),base.shape[-1]))
        result=result.reshape(len(GRID),len(HISTORY),len(SEEDS),-1).mean(2)
        observed[t]=result
        for j,w in enumerate(GRID):
            for i,k in enumerate(HISTORY):
                f,kap,ba,acc,auc=result[j,i]
                rows.append(dict(task=t,arm=k,weight=w,n=len(truth),f1=f,kappa=kap,
                                 balanced_accuracy=ba,accuracy=acc,auroc=auc))
    groups={}
    for _,tasks in scope.items():
        h=key(tasks)
        if h in groups:
            continue
        assert tasks and all(t in eligible for t in tasks)
        avg=np.stack([observed[t]for t in tasks]).mean(0)
        chosen={}
        for name,m in [('shared',avg.mean(1)),*[(a,avg[:,i,:]) for i,a in enumerate(HISTORY)]]:
            candidates=[(float(v[0]),float(np.nan_to_num(v[-1],nan=-1.)),-w) for v,w in zip(m,GRID,strict=True)]
            chosen[name]=float(-max(candidates)[2])
        groups[h]=dict(tasks=tasks,alpha=chosen)
        print('calibration',tasks,chosen,flush=True)
    path=CAL/'grid.csv'
    h=table(path,rows)
    publish(STRENGTH,dict(spec=spec,groups=groups,grid=h,utc=utc(),seconds=monotonic()-started,
       resolution='macro F1, AUROC at exact tie, then smaller weight, only eligible completed calibration windows'))
    return strengths()


def strengths():
    note=read(STRENGTH)
    assert note['spec']==receipts('calibrate') and note['grid']==sha(CAL/'grid.csv')
    assert all(a in GRID for v in note['groups'].values() for a in v['alpha'].values())
    return note['groups']


def weights(alpha):
    w=dict.fromkeys(ARMS,alpha['shared'])
    w[BASE]=0.
    for arm,alt in CALARM.items():
        w[alt]=alpha[arm]
    for name in FIXED:
        w[name]=.25
    return np.array([w[k]for k in ARMS])


def freeze():
    if FROZEN.is_file():
        print('prior predictions verified',verify())
        return
    start=monotonic()
    previous=strengths()
    spec=receipts('replay')
    files={}
    logging=[]
    for t in TASKS:
        d=data(t,'replay')
        tasks=earlier(t,'replay','calibrate')
        rule=previous[key(tasks)]
        assert rule['tasks']==list(tasks)
        coefs=weights(rule['alpha'])
        base,delta,extra=effects(t,'replay',ARMS)
        p=combine(base,delta,coefs)
        pred=decision(d,p)
        np.testing.assert_array_equal(pred[0],d['pred'])
        np.testing.assert_array_equal(p[0],base)
        assert not np.any((p-base)[extra['article']==''])
        a=ARMS.index(MAIN)
        b=ARMS.index('auto_equal')
        np.testing.assert_array_equal(extra['article'][a]!='',extra['article'][b]!='')
        np.testing.assert_array_equal(extra['hash'][a],extra['hash'][ARMS.index('agent_title')])
        for j,k in enumerate(ARMS):
            filled=extra['article'][j]!=''
            changed=(p[j]!=base).any(-1)
            assert np.all(changed<=filled)
            counts=Counter(extra['status'][j].ravel().tolist())
            logging.append(dict(task=t,arm=k,assigned=filled.size,alpha=coefs[j],reads=int(filled.sum()),
                invalid=counts['invalid'],stops=counts['stop'],no_material=counts['empty'],
                unchanged=int((~changed).sum()),changed=int(changed.sum()),
                changes=int((pred[j]!=pred[0]).sum()),missing=0))
        files[t]=save_npz(OUTPUT/(t+'.npz'),arms=ARMS,seeds=SEEDS,weights=coefs,ids=d['ids'],times=d['times'],
            dates=d['dates'],end=d['end'],p=p,pred=pred,**extra)
    audit=table(OUTPUT/'audit.csv',logging)
    publish(FROZEN,dict(spec=spec,calibration=sha(STRENGTH),files=files,audit=audit,utc=utc(),
           seconds=monotonic()-start,protocol=sha(PLAN),prior_eligibility=check()['prior'],
           test_labels=False,review_truth_read=False))
    print('frozen',verify(),len(ARMS),'arms')


def verify():
    receipt=read(FROZEN)
    assert receipt['spec']==receipts('replay') and receipt['calibration']==sha(STRENGTH)
    assert receipt['protocol']==sha(PLAN) and not receipt['test_labels'] and not receipt['review_truth_read']
    assert receipt['audit']==sha(OUTPUT/'audit.csv')
    for t in TASKS:
        assert receipt['files'][t]==sha(OUTPUT/(t+'.npz'))
    return sha(FROZEN)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('job',choices=['calibrate','freeze','verify'])
    opt=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'predict.lock').open('a+') as guard:
        flock(guard,LOCK_EX|LOCK_NB)
        if opt.job=='calibrate':
            print(calibrate())
        elif opt.job=='freeze':
            freeze()
        else:
            print(verify())

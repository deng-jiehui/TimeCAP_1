"""Only first-period outcomes reward questions. Pre-selection sees no results of a search."""
from replay_data import (OUT, SEED, SEEDS, TASKS, check, data, policy_truth, read, publish, sha, utc, np, ready,
    digest, monotonic, FROZEN, each, Counter, Path, ArgumentParser, table)
from replay_plan import PLAN, contract, MAIN, SHUFFLE, INIT, ALT, key, histories, earlier
from replay_read import evidence, file, change, TEXT
from replay_retrieve import requests_path, before
from replay_writer import prompt, rows

DIR=OUT/'learn'
CREDIT=DIR/'feedback.json'


def utility(base, outcome, mass):
    """Marginal reduction in squared probability loss at the same frozen forecast."""
    target=np.eye(base.shape[-1])[int(outcome)]
    return float((2*(target-base)*change(base,mass)).sum(-1).mean())


def proposals(s):
    first=rows(s,INIT)
    second=rows(s,ALT)
    for (t,i),a,b in zip(each(s),first,second,strict=True):
        assert a['id']==b['id']==data(t,s)['ids'][i] and a['cut']==b['cut']==data(t,s)['times'][i]
        yield t,i,a,b


def credit():
    started=monotonic()
    contract()
    s='fit'
    spec=dict(plan=sha(PLAN),calculation=sha(Path(__file__)),queries=before(s),
              returned=sha(requests_path(s)),read=sha(file(s)),seed=SEED)
    if ready(CREDIT,spec):
        return read(CREDIT)
    assert not FROZEN.exists()
    inputs=read(requests_path(s))['rows']
    judge=evidence(s)
    labels={t:policy_truth(t,'fit') for t in check()['qualify']}
    cases=[]
    for (t,i,a,b),docs,v in zip(proposals(s),inputs,judge['rows'],strict=True):
        assert docs['id']==v['id']==a['id']
        both=(INIT,ALT)
        hits=[docs['hits'][g] for g in both]
        reward=[None,None]
        direction=0
        if t not in labels:
            status='control'
        elif any(d['status']!='search' for d in hits):
            status='missing'
        elif hits[0]['body']==hits[1]['body']:
            status='same text'
        elif a['query']==b['query']:
            raise ValueError('same query returned different text')
        else:
            p=data(t,s)['p'][:,i]
            reward=[utility(p,labels[t][i],judge['raw'][v['keys'][g][TEXT]]) for g in both]
            direction=int(np.sign(reward[0]-reward[1]))
            status='first' if direction>0 else 'alternative' if direction<0 else 'tie'
        cases.append(dict(id=a['id'],task=t,i=i,cut=a['cut'],mature=int(data(t,s)['end'][i])+1,
                 status=status,first=reward[0],second=reward[1],direction=direction,
                 same_document=bool(hits[0]['article'] and hits[0]['article']==hits[1]['article'])))
    stats=[]
    for t in TASKS:
        sub=[r for r in cases if r['task']==t]
        tally=Counter(r['status'] for r in sub)
        stats.append(dict(task=t,n=len(sub),qualified=t in labels,first=tally['first'],second=tally['alternative'],
            tie=tally['tie'],identical=tally['same text'],excluded=tally['control'],missing=tally['missing']))
    scheme=table(DIR/'feedback.csv',stats)
    publish(CREDIT,dict(spec=spec,utc=utc(),cases=cases,table=scheme,seconds=monotonic()-started))
    print((DIR/'feedback.csv').read_text(),flush=True)
    return read(CREDIT)


def lessons():
    all_cases=credit()['cases']
    pairs={}
    lookup={}
    for item,(t,i,a,b) in zip(all_cases,proposals('fit'),strict=True):
        if item['direction']==0:
            continue
        msg=prompt(t,'fit',i)
        keys=[]
        for origin in (a,b):
            assert origin['status']=='search'
            q=origin['raw']
            h=digest([msg,q])
            assert lookup.setdefault(h,(msg,q))==(msg,q)
            keys.append(h)
        assert keys[0]!=keys[1]
        pairs[item['id']]=(keys,item)
    assert pairs
    schedules={}
    for h,tasks in histories().items():
        block=[(k,r) for k,r in pairs.values() if r['task'] in tasks]
        assert block
        for seed in SEEDS:
            directions=np.asarray([r['direction'] for k,r in block])
            random_signs=directions.copy()
            rng=np.random.default_rng(seed)
            for t in tasks:
                ix=[j for j,(k,r) in enumerate(block) if r['task']==t]
                random_signs[ix]=rng.permutation(random_signs[ix])
                assert Counter(random_signs[ix])==Counter(directions[ix])
            for policy,prefs in ((MAIN,directions),(SHUFFLE,random_signs)):
                order=[k if sign==1 else k[::-1] for (k,r),sign in zip(block,prefs,strict=True)]
                schedules[h,policy,seed]=dict(pairs=order,origins=[r['id'] for k,r in block],
                    changed=int((prefs!=directions).sum()),mature=max(r['mature']for k,r in block))
    return lookup,schedules


def run():
    jobs,plan=lessons()
    print(len(jobs),'proposals, training pairs by prefix and policy:',{str(k):len(v['pairs'])for k,v in plan.items()})


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()

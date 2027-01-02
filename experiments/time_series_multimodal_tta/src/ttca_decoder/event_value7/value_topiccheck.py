"""Diagnose the difference between stability of a signal and stability of its numerical payoff on old training data."""
from value_topiccredit import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,SPEC,combine,eligible,services,lookup,evidence,AREA)
from value_setledger import account,align,FINAL,evaluate_actions
import value_topiccredit,value_setledger

REPORT=AREA/'transfer.json'


def correlation(x,y):
    a=np.asarray(x,dtype=float).ravel();b=np.asarray(y,dtype=float).ravel()
    if len(a)<2 or not np.std(a)or not np.std(b):return ''
    return float(np.corrcoef(a,b)[0,1])


def statistics(t):
    ids,h,d=account(t)
    z=combine(t);p=z['p'].mean(0)
    before=z['phase']==0
    x=h['value'][z['ix']]
    common=before&(z['times']==z['start'])
    def strength(rows):return evidence(x[rows],p[rows],z['y'][rows])[0]
    raw=h['brier'].sum(0)
    later=d['brier'].sum(0)
    gate=evaluate_actions(align(t,d,1),d,d['coefficients'])['gain'].sum(0)
    return dict(ids=ids,early=raw,later=later,gated=gate,x=strength(before),y=strength(~before),
       immediate=strength(common)if common.any()else None)


def compare(t,d):
    a=d[t]
    for k in services(t):
        idx=[i for i,v in enumerate(a['ids'])if lookup(v).kind==k]
        past=a['early'][idx];now=a['later'][idx]
        row=dict(task=t,service=k,questions=len(idx),both_positive=int(((past>0.)&(now>0.)).sum()),
            payoff=correlation(past,now),gated=correlation(past,a['gated'][idx]),
            direction=correlation(a['x'][idx],a['y'][idx]),
            immediate=''if a['immediate']is None else correlation(a['immediate'][idx],a['y'][idx]))
        yield row


def cross(t,d):
    a=d[t]
    for other,b in d.items():
        if other==t or SPEC[t]['classes']!=SPEC[other]['classes']:continue
        for k in services(t):
            codes=sorted(set(v for v in a['ids']if lookup(v).kind==k)&set(b['ids']))
            if len(codes)<2:continue
            i=[a['ids'].index(v)for v in codes];j=[b['ids'].index(v)for v in codes]
            yield dict(target=t,other=other,service=k,questions=len(i),
                 early_other=correlation(b['x'][j],a['y'][i]),concurrent=correlation(b['y'][j],a['y'][i]))


def run():
    tic=monotonic()
    spec=dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),inputs=sha(FINAL),
              code=[sha(Path(k.__file__))for k in (value_topiccredit,value_setledger)])
    if not REPORT.exists():
        d={t:statistics(t)for t in TASKS if t in eligible()}
        result={k:table(AREA/(k+'.csv'),[r for t in d for r in f(t,d)])for k,f in
                [('transfer',compare),('concurrent',cross)]}
        publish(REPORT,dict(spec=spec,files=result,utc=utc(),seconds=monotonic()-tic))
    m=read(REPORT)
    assert m['spec']==spec
    for k,v in m['files'].items():assert sha(AREA/(k+'.csv'))==v
    print(utc(),m['files'])


if __name__=='__main__':
    ArgumentParser().parse_args();run()

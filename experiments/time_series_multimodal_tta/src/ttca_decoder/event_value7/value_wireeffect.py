"""Attribute archive expansion to newly answered requests versus displacement at exactly the same clocks."""
from value_wirecheck import (np,Path,TASKS,SEED,SEEDS,sha,read,publish,table,utc,monotonic,ArgumentParser,
    DONE,STUDY,SILO,ORIGINAL,UNION,HOLD,OWN,TURN,VALID,CHECK,part,offset,spec,actions,prior,replay)
import value_wirecheck

FILE=STUDY/'turnover.json'
ADD='filled'
LOST='displaced'
SAME='unchanged'
SKIP='no_query'
MISS='missing'


def partition(q,old,new,fresh):
    assert q.dtype==fresh.dtype==bool
    a,b=old!='',new!=''
    assert q.shape==a.shape==b.shape==fresh.shape
    assert not ((a|b)&~q).any()and not (fresh&~b).any()and not (a&~b).any()
    assert np.array_equal(old[~fresh],new[~fresh])
    masks={ADD:~a&fresh,LOST:a&fresh,SAME:b&~fresh,MISS:q&~b,SKIP:~q}
    assert np.all(sum(v.astype(int)for v in masks.values())==1)
    return masks


def extract(d,k,scope,how):
    head='_'.join([scope,how,k,''])
    return {n[len(head):]:x for n,x in d.items()if n.startswith(head)}


def report(t,k,r,d):
    z=prior(t,k)
    ix=offset(t,k)
    np.testing.assert_equal(r['ids'][ix],z['ids'])
    np.testing.assert_equal(r['times'][ix],z['times'])
    a=extract(d,k,ORIGINAL,HOLD)
    b=extract(d,k,UNION,HOLD)
    c=extract(d,k,UNION,OWN)
    np.testing.assert_equal(b['key'],c['key'])
    np.testing.assert_equal(b['news'],r['replaces'][ix])
    np.testing.assert_equal(a['key']!='',r['match'][ix]>=0)
    groups=partition(r['requests'][ix]!='',a['key'],b['key'],b['news'])
    for key in ('specific','stamp','key','active','shift','raw_gain','raw_net','gain','net'):
        mask=~b['news']
        np.testing.assert_equal(a[key][mask],b[key][mask])
    np.testing.assert_equal(a['amount'],b['amount'])
    rows=[]
    for j,name in enumerate(actions(part(k))):
        for reason,mask in groups.items():
            m=mask[:,j]
            def total(data,key):return float(data[key][m,j].sum())
            def count(data,key):return int(data[key][m,j].sum())
            def diff(data,key):return total(data,key)-total(a,key)
            def direct(data):return count(data,'specific')
            rows.append(dict(task=t,period=k,arm=name,group=reason,n=int(m.sum()),
                 before=direct(a),after=direct(b),old_used=count(a,'active'),used=count(b,'active'),
                 old_gain=total(a,'gain'),new_gain=total(b,'gain'),delta=diff(b,'gain'),
                 delta_net=diff(b,'net'),raw_delta=diff(b,'raw_gain'),raw_net=diff(b,'raw_net'),
                 refit_delta=diff(c,'gain'),refit_net=diff(c,'net')))
    return rows


def audit():
    start=monotonic();cfg=dict(code=sha(Path(__file__)),lock=sha(DONE),
      writer=sha(Path(value_wirecheck.__file__)),seed=SEED,seeds=list(SEEDS))
    if not FILE.exists():
        records=[]
        proof=read(DONE);assert proof['cfg']==spec()
        for t in TASKS:
            p=SILO/'comparison'/(t+'.npz')
            g=STUDY/'comparison'/(t+'.json')
            assert sha(g)==proof['files'][t]and read(g)['data']==sha(p)
            with np.load(p,allow_pickle=False)as h:d=dict(h)
            seen={}
            for k in (TURN,VALID,CHECK):
                if part(k)not in seen:seen[part(k)]=replay(t,part(k))
                records.extend(report(t,k,seen[part(k)],d))
            print(utc(),t,len(records),round(monotonic()-start,2),flush=True)
        publish(FILE,dict(cfg=cfg,table=table(FILE.with_suffix('.csv'),records),
           seconds=monotonic()-start,utc=utc()))
    f=read(FILE)
    assert f['cfg']==cfg and f['table']==sha(FILE.with_suffix('.csv'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args()
    audit()

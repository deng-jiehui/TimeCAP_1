"""Check which event each committed reservation in the paired-query study actually bought."""
from value_twinorders import ROOT,MENU,SIGN,FIT,TRIAL,BOTH,read,sha,Path,publish,utc,monotonic,np,Counter
from value_twintrial import RUN,CLOSE,mark,note,table,TASKS,SEED,SEEDS,curriculum,OUT
import re
import value_twinorders,value_twintrial

CHECK=ROOT/'audit.json'


def framing(a,b):
    def terms(x):
        return re.sub(r'^(?:higher|lower)\s+','',' '.join(x.strip().lower().split()))
    return dict(opposing_words=bool(re.match(r'^(?:higher|lower)\s+',b,re.I)),
            repeated=bool(b and terms(a)==terms(b)))


def extract(t,meta,answers):
    orders=note(CLOSE).parent/(t+'.json')
    assert sha(orders)==read(note(CLOSE))['files'][t]
    f=RUN/CLOSE/(t+'.json')
    assert sha(f)==read(f.parent/'complete.json')['files'][t]
    stage=f.with_suffix('.npz');path=orders.with_suffix('.npz')
    assert sha(stage)==read(f)['file']and sha(path)==read(orders)['file']
    with np.load(path,allow_pickle=False)as u:
        ids=u['ids'];index=u[BOTH]
    with np.load(stage,allow_pickle=False)as y:
        k=list(y['arms']).index(BOTH)
        rows={a:y[a][k]for a in ('modified','receipt','seen','hits','cost','flip','q')}
        np.testing.assert_equal(y['ids'],ids)
        np.testing.assert_equal(rows['q'],index)
    if t not in meta:
        assert not (index>=0).any()
        return
    records=meta[t]['plans'][BOTH]
    model=curriculum()[t]
    for i in np.flatnonzero(index>=0):
        code=int(index[i]);j=records['first'][code];v=answers[t,j]
        r=model['actions'][code]
        m=r['measure'];field=model['fields'][m];rank=v['order'].index(m)
        assert r['direction']==v['direction']and v['outcome']=='ok'
        assert m==rows['receipt'][i]
        assert rows['seen'][i]or not rows['modified'][i]
        yield dict(task=t,position=int(i),sample=str(ids[i]),slot=j,code=code,topic=v['topic'],query=v['query'],
            direction=r['direction'],rank=rank+1,category=field['category'],source=field['source'],field=field['metric'],
            in_topic_list=m in v['choices'],in_positive_list=m in v['single'],
            **framing(v['keywords'],v['avoid']),**{a:int(u[i])for a,u in rows.items()})


def report():
    t0=monotonic();source=read(MENU);prompts=read(SIGN)
    spec=dict(seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),choices=sha(SIGN),
             orders=sha(note(CLOSE)),ledger=sha(RUN/CLOSE/'complete.json'),terms=sha(MENU),
             trial=sha(mark(TRIAL,CLOSE)),scripts=[sha(Path(m.__file__))for m in (value_twinorders,value_twintrial)])
    questions={(row['t'],row['slot']):row for row in prompts['rows']if row['arm']==BOTH}
    if not CHECK.exists():
        assert not (OUT/'frozen.json').exists()
        r=[v for t in TASKS for v in extract(t,source['options'],questions)]
        summary=Counter((v['task'],v['slot'],v['field'])for v in r)
        print(summary)
        flags={k:int(sum(int(v[k])for v in r))for k in
               ('in_topic_list','in_positive_list','opposing_words','repeated','seen','hits','cost','modified','flip')}
        csv=table(CHECK.with_suffix('.csv'),r)
        publish(CHECK,dict(spec=spec,n=len(r),counts=flags,receipt=csv,utc=utc(),seconds=monotonic()-t0))
    z=read(CHECK)
    assert z['spec']==spec and z['receipt']==sha(CHECK.with_suffix('.csv'))
    return z


if __name__=='__main__':
    from argparse import ArgumentParser
    ArgumentParser().parse_args()
    print(utc(),report()['counts'])

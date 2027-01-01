"""Same addresses in training and evaluation. Reuse frozen single-document readings and fill only lookup holes."""
from value_relay import (SEED,SEEDS,TASKS,OUT,Path,sha,digest,publish,table,read,np,utc,monotonic,
    ArgumentParser,Counter,defaultdict,lru_cache,effects,topics,note,description,record_ids,newest,
    stamp as previous)
from value_locate import (additional,addresses,slot,expanded,token,load as original,VERSION)
from value_assimilate import state
from value_data import save_npz
from value_intent import ROOT
import value_transfer,value_locate,value_predicates,value_relay

BASE=ROOT/'returns'
VOCAB='cal'
STAGES=('fit','cal','review')
FACTS=('doc','passage','time')


def historical(t,z,d,m):
    db=expanded()
    menu=topics(t,VOCAB)
    n=len(z['ix']);k=len(menu)
    values=dict(doc=np.full((n,k),'',dtype='U96'),passage=np.full((n,k),'',dtype='U96'),
              time=np.zeros((n,k),dtype=np.int64))
    for i in range(n):
        row=addresses(t,VOCAB,z,i,db)
        for j in range(k):
            item=row[slot('exact',j)]
            for name,source in [('doc','article'),('passage','body'),('time','published')]:
                values[name][i,j]=item[source]
    idx,extra=additional(t,'fit',z,d,values,db)
    used=(idx>=0)
    assert np.array_equal(used,values['doc']!='')
    group=record_ids(d,m);old=[]
    for record in menu:old.append(newest(d,group[tuple(record['key'])],n))
    old=np.column_stack(old)
    stats=dict(filled=int((idx>=len(d['i'])).sum()),formerly=int((old>=0).sum()),
           different=int(((idx!=old)&(idx>=0)&(old>=0)).sum()),newly_missing=int(((old>=0)&(idx<0)).sum()))
    full={g:np.concatenate((arr,extra[g]))if g in extra else arr for g,arr in
            ({k:d[k]for k in ('i','issuer','time','key','body')}|{k:m[k]for k in ('family',*VERSION)}).items()}
    return values,full,idx,stats


def replay(t,s):
    z,b,d=original(t,s)
    current={tuple(topic['key']):j for j,topic in enumerate(topics(t,s))}
    positions={k:i for i,k in enumerate(b['order'])}
    columns=[]
    for r in topics(t,VOCAB):
        k=current.get(tuple(r['key']))
        columns.append(positions[slot('exact',k)]if k is not None else -1)
    cols=np.asarray(columns)
    idx=b['access'][:,cols].copy()
    idx[:,cols<0]=-1
    fields={k:b[k][:,cols].copy() for k in FACTS}
    for k in FACTS:fields[k][:,cols<0]=(0 if k=='time'else '')
    return z,fields,d,idx,dict(filled=0,absent=int((cols<0).sum()))


def build(t,s):
    if s=='fit':
        z,_,_,d,m=effects(t,s)
        fields,full,idx,stats=historical(t,z,d,m)
    else:z,fields,full,idx,stats=replay(t,s)
    official=state(t,s)
    for k in ('ix','ids','p','pred','off','slope'):np.testing.assert_array_equal(z[k],official[k])
    mask=idx>=0
    ix,j=np.where(mask)
    ok=idx[mask]
    names=np.array([r['key']for r in topics(t,VOCAB)])
    assert np.array_equal(mask,fields['doc']!='') and np.array_equal(mask,fields['time']>0)
    np.testing.assert_array_equal(full['issuer'][ok],names[j,1])
    np.testing.assert_array_equal(full['family'][ok],names[j,0])
    np.testing.assert_array_equal(full['i'][ok],ix)
    for name,col in [('key','doc'),('body','passage'),('time','time')]:
        np.testing.assert_array_equal(full[name][ok],fields[col][mask])
    assert np.all(fields['time'][mask]<z['times'][ix])
    arrays={k:np.where(mask[...,None],full[k][idx],0.)for k in VERSION}
    info=dict(stats,records=int(mask.sum()),positions=len(z['ids']),publications=len(names))
    return dict(names=names,ids=z['ids'],ix=z['ix'],found=mask,**fields,**arrays),info


def settings(s):
    return dict(signals=sha(previous(s)),clock=s,seed=SEED,seeds=list(SEEDS),vocabulary=sha(note(VOCAB)),
          cache=[]if s=='fit'else [sha(token(t,s))for t in TASKS],
          parents=[sha(Path(m.__file__))for m in (value_locate,value_transfer,value_predicates,value_relay)],
          code=sha(Path(__file__)),versions=list(VERSION))


def flag(s):return BASE/s/'complete.json'


def run(s):
    cfg=settings(s);tick=monotonic()
    mark=flag(s)
    if mark.is_file():
        for t in TASKS:access(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        path=mark.parent/(t+'.npz')
        h=path.with_suffix('.json')
        if not h.is_file():
            start=monotonic();items,info=build(t,s)
            if path.exists():
                with np.load(path,allow_pickle=False)as old:
                    for k,v in items.items():np.testing.assert_array_equal(old[k],v)
            else:save_npz(path,**items)
            publish(h,dict(cfg=cfg,summary=info,file=sha(path),seconds=monotonic()-start,utc=utc()))
        assert read(h)['cfg']==cfg and read(h)['file']==sha(path)
        files[t]=sha(h)
        print(utc(),t,s,read(h)['summary'],round(monotonic()-tick,1))
    publish(mark,dict(cfg=cfg,files=files,utc=utc(),seconds=monotonic()-tick))


@lru_cache(21)
def access(t,s):
    h=flag(s);info=read(h)
    path=h.parent/(t+'.npz')
    head=path.with_suffix('.json')
    assert info['cfg']==settings(s)and info['files'][t]==sha(head)and read(head)['file']==sha(path)
    with np.load(path,allow_pickle=False)as f:d=dict(f)
    z=state(t,s)
    for col in ('ids','ix'):np.testing.assert_array_equal(d[col],z[col])
    return z,d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=STAGES)
    for s in p.parse_args().stages:run(s)

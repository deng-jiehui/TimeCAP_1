"""Permit different, already settled target dates with a common issue clock. Keep old signed readers intact."""
from value_transfer import (np,OUT,BASE,TASKS,Path,lru_cache,utc,monotonic,publish,read,digest,sha,SEED,SEEDS,
    ArgumentParser,previous,joint,adjust,training,articles,defaultdict,stamp,peers)
from unittest.mock import patch
import value_transfer

READER="c4cfab376de5e8057a93f212ccacc87a8d6efd38b735e854fca610c9d2bb884f"
STAGE="review"
ORIGINAL=value_transfer.settled
AUDIT=BASE/STAGE/'clock_check.json'


def validate(ids,clocks,ends,first):
    times=np.asarray(clocks);adjacent=np.diff(times)
    assert len(set(ids))==len(ids)==len(ends)==len(times)
    assert np.all(adjacent>=0)
    assert np.all(np.asarray(ends)>times)and max(ends)<first
    ties=adjacent==0
    assert np.all(np.diff(ends)[ties]>0)
    return int(ties.sum())


@lru_cache(21)
def cohort(t,s,first):
    if s!=STAGE:return ORIGINAL(t,s,first)
    ids=[];p=[];context=[];labels=[];ends=[];clocks=[]
    sources=defaultdict(list);seen=set()
    for part in previous(s):
        assert part in ('early','fit','cal')
        z=joint(t,part)[0]
        idx=np.flatnonzero(z['end']<first)
        if not len(idx):continue
        p.append(z['p'][:,idx].mean(0));context.append(adjust(z)[idx])
        labels.extend(training(t)[z['ix'][idx]])
        ends.extend(z['end'][idx]);clocks.extend(z['times'][idx])
        for i in idx:
            uid=z['ids'][i];j=len(ids);ids.append(uid)
            items=sorted(articles(uid,z['times'][i]),key=lambda item:(-item[2],item[0],item[1]))
            for family,identity,ts,fields in items:
                assert ts<z['times'][i]
                if (family,identity)in seen:continue
                seen.add((family,identity))
                sources[family].append((j,fields))
    if not ids:return None
    validate(ids,clocks,ends,first)
    return dict(p=np.concatenate(p),x=np.concatenate(context),y=np.asarray(labels),end=max(ends),ids=ids,
                entries=dict(sources),times=np.asarray(clocks))


def run(job):
    spec=dict(fix=sha(Path(__file__)),reader=sha(Path(value_transfer.__file__)),seed=SEED,seeds=list(SEEDS),
              rules='unique ids, nondecreasing cutoff, distinct and ordered targets on ties, strict settlement')
    assert spec['reader']==READER
    if AUDIT.is_file():
        doc=read(AUDIT)
        assert doc['spec']==spec and doc['output']==sha(stamp(STAGE))
    with patch.object(value_transfer,'settled',cohort):
        if job=='transfer':
            value_transfer.run(STAGE)
            if not AUDIT.exists():
                counters={}
                for t in TASKS:
                    guard=int(joint(t,STAGE)[0]['times'].min())
                    for site in peers(t):
                        b=cohort(site,STAGE,guard)
                        if b is not None:
                            assert b['end']<guard
                            counters[t+'/'+site]=dict(rows=len(b['ids']),ties=int((np.diff(b['times'])==0).sum()),
                               id=digest(b['ids']),last=int(b['end']),until=guard)
                publish(AUDIT,dict(spec=spec,output=sha(stamp(STAGE)),cohorts=counters,utc=utc()))
            return
        assert job=='locate'and AUDIT.is_file()
        import value_locate
        value_locate.run(STAGE)
        proof=AUDIT.with_name('lookup_check.json')
        config=dict(spec=spec,cohorts=sha(AUDIT),lookups={t:sha(value_locate.token(t,STAGE))for t in TASKS})
        if proof.is_file():assert config==read(proof)
        else:publish(proof,config)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=('transfer','locate'))
    run(p.parse_args().job)

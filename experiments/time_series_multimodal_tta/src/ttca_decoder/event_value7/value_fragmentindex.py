"""Time-scoped semantic index over exact body passages. Keep coverage for every cutoff."""
from value_data import (OUT,SEED,SEEDS,TASKS,SETUP,np,sha,Path,read,ArgumentParser,
           digest,lru_cache,monotonic,utc)
from value_passagebank import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,INVENTORY,book,docrows,records,
           segment,split,terms,articles,state)
from value_issuertext import load as releases,STORE as ISSUERS,INDEX as LEDGER,recent
from value_index import storage,vi,signature,clean,META
from value_entrant import STAMP,informative
import value_issuertext,value_passagebank,value_index

ROOT=OUT/'testimony'/'semantic'
TAG='dated_fragments_'


@lru_cache(1)
def added():
    rows=releases()
    texts=[];owner=[];first=[0]
    for i,row in enumerate(rows):
        body=(ISSUERS/(row['body']+'.txt')).read_text()
        for a,b in split(body):
            part=body[a:b]
            if terms(part):
                texts.append((a,b,part));owner.append(i)
        assert first[-1]<len(owner)
        first.append(len(owner))
    return dict(texts=texts,first=np.asarray(first),owner=np.asarray(owner),
                time=np.array([r['time']for r in rows],np.int64),rows=rows)


def boundaries():
    return len(book()['owner']),len(book()['begin'])-1


def text(j):
    end,_=boundaries()
    assert j>=0
    return segment(j) if j<end else added()['texts'][j-end][2]


def provenance(j):
    assert j>=0
    limit,docs=boundaries()
    if j<limit:
        a=book();i=a['owner'][j];d=articles()
        return int(i),int(d['time'][i]),str(d['channel'][i]),str(d['publisher'][i]),int(a['low'][j]),int(a['high'][j])
    x=added();i=x['owner'][j-limit];a,b,_=x['texts'][j-limit]
    return int(docs+i),int(x['time'][i]),'release',x['rows'][i]['company'],a,b


def spans(indices,ptr,offset):
    if not len(indices):return np.empty(0,np.int32)
    return np.concatenate([np.arange(ptr[k]+offset,ptr[k+1]+offset,dtype=np.int32) for k in indices])


@lru_cache(36)
def support(t,s):
    z=state(t,s)
    limit,docs=boundaries()
    fields=book();x=added();a=articles()
    ids=[];ptr=[0]
    for ix,at in zip(z['ix'],z['times'],strict=True):
        ordinary=docrows(t,ix)
        assert np.all((at-a['time'][ordinary]>0)&(at-a['time'][ordinary]<=MAX_AGE))
        more=np.arange(len(x['time']))[recent(x['time'],at,MAX_AGE)]
        assert np.all((at-x['time'][more]>0)&(at-x['time'][more]<=MAX_AGE))
        # The additional public issuances are in the same index for every task.
        u=spans(ordinary,fields['begin'],0)
        v=spans(more,x['first'],limit)
        ids.extend((u,v));ptr.append(ptr[-1]+len(u)+len(v))
    return np.array(ptr),np.concatenate(ids)


def visible(t,s,i):
    ptr,items=support(t,s)
    return items[ptr[i]:ptr[i+1]]


@lru_cache(4)
def relevant(s):
    return np.unique(np.concatenate([support(t,s)[1]for t in TASKS if t in informative()]))


def strings(s):
    for j in relevant(s):yield clean(text(j))


def spec(s):
    return dict(stage=s,algorithm=sha(Path(__file__)),index=sha(INVENTORY),issuer=sha(LEDGER),roles=sha(STAMP),
          setup=sha(SETUP),source=[sha(Path(m.__file__))for m in (value_passagebank,value_issuertext,value_index)],
          seed=SEED,seeds=list(SEEDS),age=MAX_AGE,representation='body segment without heading')


def note(s):return META/(TAG+s+'.json')


@lru_cache(2)
def vectors(s):
    assert read(note(s))['spec']['training']==spec(s)
    with storage():return vi.check_vectors(strings(s),note(s))


def build(s,gpu):
    tic=monotonic()
    if note(s).exists():
        vectors(s);print(s,'verified');return
    n=len(relevant(s));print(utc(),s,n,'segments',len(added()['owner']),'on added releases',flush=True)
    if gpu is None:
        unique={signature(k)for k in strings(s)}
        print(len(unique),'unique',s,round(monotonic()-tic,2),'seconds')
        return
    # The common RTX 3090 loader checks physical 0 -> logical 2, physical 1 -> logical 3 and UUID.
    with storage():vi.ingest(TAG+s,strings(s),gpu,spec(s))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=STARTS)
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args();build(a.phase,a.physical)

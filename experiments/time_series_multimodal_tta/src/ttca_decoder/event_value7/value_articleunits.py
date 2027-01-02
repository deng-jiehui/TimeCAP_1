"""Trace actual postings within individual reports, deduplicated comments and half-hour bins."""
from value_broadcastreplica import (np,Path,SEED,SEEDS,OUT,TASKS,ArgumentParser,read,sha,publish,table,utc,
    monotonic,write_file,CLOSE,mark,result,pick,strict,train,new_prior,forecast,INVENTORY,side,REFERENCE,
    NAMES,PROVIDERS,desk,observed,BASES,OPEN,market,mandate,requested,FULL,SAME,SAME_SEM,SAME_STAT,
    BROAD,FORCE,NO_AUTO,REDACT,NOBROADCAST,ROOT,MEAN,PRIMARY,PRIOR,freeze,review_calibration,
    pairs,evaluate,past,ORIGINAL,trade,receipt,WIRE,REGIMES)
from value_airedwords import (PUBLISHED,TALK,HOME,HALF,readback,DAY,archive,portions,verify,catalog,HOURS,
       csr_matrix,lru_cache,defaultdict,Counter)
from value_speechbank import source
from value_clippingdesk import shelf
from value_streamtext import open_terms
from array import array
from scipy.sparse import csc_matrix
import value_streamtext,value_airedwords,value_speechbank,value_clippingdesk

ALLOWED=PROVIDERS+(WIRE,)
DATA=HOME/'article_units'
LABEL=ROOT/'article_units'


@lru_cache(1)
def vocabulary():
    return sorted({w for t in TASKS for terms in market(t)[1]for w in terms})


def spec(k):
    return dict(index=k,release=REFERENCE,universe=sha(trade.DONE),basis=sha(side(k)),
        tool=sha(Path(__file__)),seed=SEED,words=vocabulary(),code=[sha(Path(m.__file__))
               for m in (value_streamtext,value_airedwords,value_speechbank,value_clippingdesk)])


def files(k):return LABEL/(k+'.json'),DATA/(k+'.npz')


def targets(r,words):
    columns=np.array([r['col'].get(w,-1)for w in words])
    counts=r['body'][:,columns.clip(min=0)].tocsr()
    if (columns<0).any():
        counts=counts.multiply((columns>=0)[None]).tocsr()
        counts.eliminate_zeros()
    counts.sort_indices()
    return counts


def formal(d,words):
    a=source();x=targets(a,words)
    loc=d['ref']
    return x[loc],d['ptr'][:-1],d['ptr'][1:],loc


def discussion(d,words):
    # FTS returns postings, not within-comment repetition. Respect the archived row ids.
    colptr=[0];seq=array('i')
    with open_terms()as (c,m):
        assert len(m['at'])<2**31-1
        np.testing.assert_equal(m['at'][d['stop']-1],d['latest'])
        assert np.all(m['at'][d['first']]>=d['begin'])
        for j,w in enumerate(words):
            assert w.isalpha()and w.isascii()and w.lower()==w
            query='SELECT rowid FROM terms WHERE terms MATCH ? ORDER BY rowid'
            seq.extend(n-1 for n, in c.execute(query,('"'+w+'"',)))
            colptr.append(len(seq))
    x=csc_matrix((np.ones(len(seq),np.int32),np.frombuffer(seq,dtype='i4'),colptr),
                   shape=(len(m['at']),len(words)))
    assert x.has_canonical_format
    return x.tocsr(),d['first'],d['stop'],np.arange(len(m['at']),dtype=np.int32)


def bins(blob,coverage,address):
    # The entire broadcast was already validated during the aggregate pass. A row dropped
    # by that pass cannot be reinstated here. Check the aggregated margins again below.
    result={j:[]for j in range(48)if coverage&(1<<j)}
    for line in blob.split(b'\n'):
        if not line:continue
        values=line.rsplit(b'\t',3)
        if len(values)!=4:continue
        w=address.get(values[2])
        if w is None:continue
        j=HOURS.get(values[1])
        if j in result:result[j].append((w,int(values[3])))
    return result


def televised(k,d,words):
    selected=np.flatnonzero(d['rule']==REFERENCE);tic=monotonic()
    first=np.zeros(len(d['count']),int);end=first.copy()
    address={w.encode():j for j,w in enumerate(words)};debug=catalog(k)
    ix=array('i');val=array('i');indptr=[0];units=[];mapped={}
    for j in selected:
        day=int(d['begin'][j]);coverage=int(d['coverage'][j])
        assert day%DAY==0 and coverage.bit_count()==d['count'][j]
        if day not in mapped:
            a=archive(k,day);left=len(units)
            if coverage:
                b=a.read_bytes()
                assert verify(b,a,k)==debug['files'][a.name]
                for pos,line in bins(portions(b),coverage,address).items():
                    for m,y in sorted(line):
                        ix.append(m);val.append(y)
                    indptr.append(len(ix));units.append(day+pos*HALF)
            mapped[day]=(left,len(units),coverage)
            if len(mapped)%250==0:print(utc(),k,len(mapped),len(ix),round(monotonic()-tic,2),flush=True)
        i,p,mask=mapped[day]
        assert coverage==mask
        first[j]=i;end[j]=p
    x=csr_matrix((np.frombuffer(val,dtype='i4'),np.frombuffer(ix,dtype='i4'),indptr),
                    shape=(len(units),len(words)))
    return x,first,end,np.asarray(units)


def ranges(first,end,n):
    sizes=end-first
    assert np.all(sizes>=0)
    p=np.concatenate(([0],np.cumsum(sizes)))
    v=np.arange(p[-1])+np.repeat(first-p[:-1],sizes)
    assert np.all((v>=0)&(v<n))
    return csr_matrix((np.ones(len(v),np.int32),v,p),shape=(len(first),n))


def verify_margins(d,k,words,x,first,end):
    rows=np.arange(len(first))if k in INVENTORY else np.flatnonzero(d['rule']==REFERENCE)
    np.testing.assert_equal(end[rows]-first[rows],d['count'][rows])
    assert not np.any(d['latest'][rows]>=d['clock'][rows])
    a=targets(d,words)[rows]
    y=ranges(first[rows],end[rows],x.shape[0])@x
    if k==TALK:
        assert (a.sign()!=y.sign()).nnz==0
        assert not np.any((a-y).data<0)
    else:assert (a!=y).nnz==0
    return int(y.sum())


def run(k):
    tic=monotonic();f,p=files(k)
    cfg=spec(k)
    if f.exists():
        assert read(f)['cfg']==cfg and sha(p)==read(f)['file']
        return
    d=shelf(k);v=vocabulary()
    if k==PUBLISHED:x,first,end,uid=formal(d,v)
    elif k==TALK:x,first,end,uid=discussion(d,v)
    else:x,first,end,uid=televised(k,d,v)
    assert len(uid)==x.shape[0]and x.has_canonical_format
    m=verify_margins(d,k,v,x,first,end)
    write_file(p,dict(first=first,end=end,uid=uid,ix=x.indices,n=x.data,ptr=x.indptr,words=v))
    publish(f,dict(cfg=cfg,file=sha(p),rows=len(uid),matches=x.nnz,certified=m,seconds=monotonic()-tic,utc=utc()))
    print(utc(),k,len(v),len(uid),x.nnz,m,round(monotonic()-tic,3),flush=True)


@lru_cache(4)
def load(k):
    f,p=files(k)
    assert read(f)['cfg']==spec(k)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as y:r=dict(y)
    r['col']={w:j for j,w in enumerate(r['words'])}
    r['x']=csr_matrix((r.pop('n'),r.pop('ix'),r.pop('ptr')),
                      shape=(len(r['uid']),len(r['col'])))
    return r


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('channel',choices=ALLOWED)
    run(p.parse_args().channel)

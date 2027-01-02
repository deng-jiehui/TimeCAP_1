"""An index of authentic, searchable passages and when each could be ordered, independent of labels."""
from value_signaltrial import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda)
from value_claimdesk import (INTAKE,FILE,SIGN,SUBJECT,library,source,items,local,global_,WIRE,
       MASKS,ALL,PARTS,TOKEN)
from value_passagebank import records,INVENTORY,signature,split,book as paragraphs
from value_hitcontext import edition,materials
from value_index import storage,vi,clean as canonical,META,DB
import value_signaltrial,value_claimdesk,value_passagebank,value_hitcontext,value_index
from datetime import datetime,timezone
import re,json,gzip,sqlite3

TITLE='assertions'
RELEASE=OUT/TITLE
FILES=CACHE/TITLE
PROOF=RELEASE/'passages.json'
LOCATION=FILES/'passages.npz'
TIMES=(TRAIN,CLOSE,'review')
MAXAGE=14*DAY
UNIT=4


def config():
    return dict(owner=sha(Path(__file__)),bench=sha(SEAL),seed=SEED,seeds=list(SEEDS),
       lib=sha(INTAKE),passages=sha(INVENTORY),sources=list(TIMES),nwords=UNIT,
       code=[sha(Path(m.__file__))for m in (value_claimdesk,value_passagebank,value_hitcontext,value_index)])


def slots(t,s):
    z=rows(t,s);c=materials()[0]
    a=[[]for _ in z['ids']]
    if t in eligible():
        for room,m,vol,timing,x,col in local(z):
            for i,h in enumerate(a):
                js=m.indices[m.indptr[i]:m.indptr[i+1]]
                if not len(js):continue
                assert np.all(c['channel'][js]==room)and np.all(c['time'][js]<z['times'][i])
                h.extend(int(v)for v in js if z['times'][i]-c['time'][v]<=MAXAGE)
    ptr=[0];idx=[]
    for i,group in enumerate(a):
        seen=set()
        for j in sorted(group,key=lambda v:(-int(c['time'][v]),str(c['refs'][v]))):
            key=c['hashes'][j]
            if key in seen:continue
            seen.add(key);idx.append(j)
        ptr.append(len(idx))
    return np.array(ptr),np.array(idx,np.int32)


def pieces(i):
    a,b=edition(i)
    for lo,hi in split(b):
        text=canonical(b[lo:hi])
        if len(TOKEN.findall(text.lower()))>=UNIT:yield lo,hi,text


def build():
    now=monotonic();cfg=config()
    if not PROOF.exists():
        use=set();v={};summary=[]
        for s in TIMES:
            for t in TASKS:
                ptr,idx=slots(t,s)
                name=t+'_'+s
                v[name+'_ptr']=ptr;v[name+'_idx']=idx
                v[name+'_ids']=rows(t,s)['ids'];v[name+'_times']=rows(t,s)['times']
                use.update(idx)
                summary.append(dict(task=t,stage=s,total=len(ptr)-1,delivered=int(sum(np.diff(ptr)>0)),
                       calls=len(idx),documents=len(set(idx))))
            print(s,len(use),round(monotonic()-now,2),flush=True)
        c=materials()[0]
        heads=[];cursor=[0];src=[];low=[];high=[];codes=[];words={};channels=[]
        for i in range(len(c['time'])):
            if i in use:
                title,text=edition(i)
                heads.append(signature(text))
                for lo,hi,r in pieces(i):
                    k=vi.signature(r)
                    if k not in words:codes.append(k);words[k]=len(words)
                    src.append(i);low.append(lo);high.append(hi);channels.append(words[k])
            else:heads.append('')
            cursor.append(len(src))
        assert len(codes)==len(words)
        v.update(first=cursor,owner=src,low=low,high=high,signatures=codes,key=channels,body=heads,
                 issued=c['time'],sender=c['publisher'],service=c['channel'])
        v={k:np.asarray(a,np.int32)if k in ('first','owner','low','high','key')else np.asarray(a)for k,a in v.items()}
        write_file(LOCATION,v)
        cores=dict(docs=len(use),pieces=len(src),unique=len(codes))
        publish(PROOF,dict(cfg=cfg,summary=cores,file=sha(LOCATION),coverage=table(PROOF.with_suffix('.csv'),summary),
                   seconds=monotonic()-now,utc=utc()))
    print(check()['summary'])


def check():
    d=read(PROOF)
    assert d['cfg']==config()and d['file']==sha(LOCATION)and d['coverage']==sha(PROOF.with_suffix('.csv'))
    return d


@lru_cache(1)
def index():
    check()
    with np.load(LOCATION,allow_pickle=False)as h:return dict(h)


@lru_cache(21)
def support(t,s):
    h=index();p=t+'_'+s
    a,b=h[p+'_ptr'],h[p+'_idx']
    z=rows(t,s)
    for key in ('times','ids'):np.testing.assert_equal(z[key],h[p+'_'+key])
    amount=np.diff(h['first'])[b]
    offset=np.r_[0,np.cumsum(amount)]
    part=offset[a]
    j=np.arange(offset[-1]) + np.repeat(h['first'][b]-offset[:-1],amount)
    assert np.all(h['issued'][h['owner'][j]]<np.repeat(z['times'],np.diff(part)))
    return part,j.astype(np.int32)


def text(j):
    h=index();d=int(h['owner'][j])
    return canonical(edition(d)[1][h['low'][j]:h['high'][j]])


@lru_cache(3)
def relevant(s):
    h=index()
    j=np.unique(np.concatenate([support(t,s)[1]for t in TASKS]))
    k,ii=np.unique(h['key'][j],return_index=True)
    return k,j[ii]


def strings(s):
    h=index()
    for k,i in zip(*relevant(s),strict=True):
        v=text(i)
        assert vi.signature(v)==h['signatures'][k]
        yield v


def tag(s):return TITLE+'_pieces_'+s
def meta(s):return META/(tag(s)+'.json')
def params(s):return dict(protocol=sha(PROOF),seed=SEED,stage=s,model=vi.EMB.name)


def inspect():
    with sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True)as c:
        already={r[0]for r in c.execute('select id from vectors')}
    d=index()
    for s in TIMES:
        k,i=relevant(s)
        h=set(d['signatures'][k]);missing=h-already
        print(s,len(k),len(missing),flush=True);already|=missing


def encode(s,physical):
    assert physical in (0,1)
    # The common loader checks physical 0 -> logical 2, physical 1 -> logical 3 and the RTX 3090 UUID.
    with storage():vi.ingest(tag(s),strings(s),physical,params(s))


@lru_cache(2)
def vectors(s):
    p=meta(s)
    assert read(p)['spec']['training']==params(s)
    with storage():v=vi.check_vectors(strings(s),p)
    d=index();k,_=relevant(s)
    ref=np.full(len(d['signatures']),-1,np.int32);ref[k]=np.arange(len(k))
    x=np.stack([v[w]for w in d['signatures'][k]])
    return ref,x


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('catalog','inspect',*TIMES))
    cli.add_argument('--physical',type=int,choices=[0,1])
    o=cli.parse_args()
    if o.stage=='catalog':build()
    elif o.stage=='inspect':inspect()
    else:encode(o.stage,o.physical)

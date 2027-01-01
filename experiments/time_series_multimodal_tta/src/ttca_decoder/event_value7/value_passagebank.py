"""Chronological archive of exact text offsets for competing event questions. No future vocabulary or weights."""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY,
    input_path,limits,prefix,data,stats)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_firmness import origin,PRIMARY,PRIOR
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
from value_measurement import (base as incumbent,CLOUD,MODE)
from value_liveissue import versions,SERIAL
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_wager import joined,frames
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_backcast import delivery,absent,moved
from value_speechbank import (source as articles,articles as recover,ids as visible,signature,BLOCK,SIGN)
from value_topicviews import stemming
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from replay_data import Model,hardware,stamp,flock,LOCK_EX,LOCK_NB
from replay_read import add_neutral
import value_seek,value_speechbank,value_liveissue,value_assimilate
import gzip,re,json,os,sqlite3
from datetime import datetime,timezone
from contextlib import ExitStack,closing
from itertools import product,chain
from hashlib import sha256
from scipy.special import softmax
from scipy.sparse import csr_matrix

ROOT=OUT/'testimony'
SECRET=CACHE/'verbatim'/'passages'
INVENTORY=ROOT/'fragments.json'
ARCHIVE=SECRET/'passages.json.gz'
INDEX=SECRET/'postings.npz'
MIN_UNITS=9
MAX_UNITS=64
CEILING=680
READER=1500
BORDER=re.compile(r'(?:[\n\r]+|&&+|\.\.\.+[ \t]*|\.(?=\s+[A-Z])|[;!?]+(?=\s))')
WORD=re.compile(r"[A-Za-z][A-Za-z0-9-]{1,28}")
REDUNDANT=frozenset('forecast forecasts expected market published today time prices report reports weather question data information outcomes evidence day hours week session next conditions checks'.split())
STARTS=(EARLY,TRAIN,CLOSE,'review')
MAX_AGE=DAY*14
LANG='verbatim substrings of the clock-admitted representation (including interval and aerodrome adapters)'


def tokens(text):
    return WORD.findall(text.lower())


@lru_cache(70000)
def key(w):
    return stemming(w)if w not in BLOCK and w not in REDUNDANT else ''


def terms(text):
    return tuple(x for w in tokens(text)if (x:=key(w)))


def split(text):
    # Index byte-for-byte content within the same dated representation. Never combine different documents.
    start=0;last=0;n=0
    for edge in chain((m.end()for m in BORDER.finditer(text)),[len(text)]):
        if edge<=last:continue
        stage=text[last:edge];amount=len(stage.split())
        if last>start and (amount+n>MAX_UNITS or edge-start>CEILING or n>=MIN_UNITS):
            yield start,last
            start=last;n=0
        if amount>MAX_UNITS or edge-start>CEILING:
            # Always advance even on an unusually long word or a single unspaced news line.
            while start<edge:
                boundary=min(edge,start+CEILING)
                p=list(re.finditer(r'\S+',text[start:boundary]))
                if len(p)>MAX_UNITS:boundary=start+p[MAX_UNITS].start()
                elif boundary<edge:
                    space=text.rfind(' ',start,boundary)
                    if space>start:boundary=space+1
                assert start<boundary<=edge
                yield start,boundary
                start=boundary
            n=0
        else:n+=amount
        last=edge
    if start<len(text):yield start,len(text)


def reconstruct(d):
    names={s:i for i,s in enumerate(d['refs'])}
    seen=[None]*len(names)
    for uid,cut,doc,ref,body in recover():
        j=names[digest([str(ref),doc['content'],doc['ts'],doc['title'],signature(body)])]
        assert doc['ts']==d['time'][j]<cut and signature(body)==d['hashes'][j]
        if seen[j]is None:seen[j]=(doc['title'],body)
        else:assert seen[j]==(doc['title'],body)
    assert all(x is not None for x in seen)
    return seen


def save(path,rows):
    if not path.exists():
        tmp=path.with_suffix('.partial.'+str(os.getpid()))
        with gzip.GzipFile(str(tmp),mode='wb',compresslevel=2,mtime=0)as f:
            for r in rows:f.write((json.dumps(r,ensure_ascii=False)+'\n').encode())
        os.chmod(tmp,0o600);os.link(tmp,path);tmp.unlink()
    with gzip.open(path,'rt')as f:
        for a,b in zip(rows,f,strict=True):assert a==tuple(json.loads(b))


def graph(rows):
    words={};ref=[0];col=[];freq=[];owner=[];length=[];a=[];b=[];docs=[0]
    for i,(_,text)in enumerate(rows):
        edge=0
        for low,high in split(text):
            assert low==edge and 0<high-low<=CEILING
            edge=high
            part=text[low:high];tt=terms(part)
            if not tt:continue
            a.append(low);b.append(high);length.append(len(tt));owner.append(i)
            for w,n in sorted(Counter(tt).items()):
                col.append(words.setdefault(w,len(words)))
                freq.append(n)
            ref.append(len(col))
        assert edge==len(text)
        docs.append(len(length))
    content={k:np.asarray(v,dtype=np.int32)for k,v in dict(ptr=ref,cols=col,freq=freq,owner=owner,
                 length=length,low=a,high=b,begin=docs).items()}
    content['vocabulary']=np.array(list(words))
    return content


def time_slices(d):
    by={};summary=[]
    for t in TASKS:
        u=data(t);ptr=[0];ids=[]
        for uid,cut in zip(u['ids'],u['times'],strict=True):
            book=visible(d,uid,cut)
            view,_=versions(d,book,cut)
            k=sorted(view,key=lambda j:(-d['time'][j],d['refs'][j]))
            seen=set()
            for j in k:
                h=d['hashes'][j]
                if h in seen:continue
                assert 0<cut-d['time'][j]<=MAX_AGE
                seen.add(h);ids.append(j)
            ptr.append(len(ids))
        by[t+'_ix']=np.asarray(ptr,dtype=np.int64)
        by[t+'_docs']=np.asarray(ids,dtype=np.int32)
        for s in STARTS[:3]:
            x=state(t,s)
            sizes=np.diff(ptr)[x['ix']]
            summary.append(dict(task=t,stage=s,n=len(sizes),covered=int((sizes>0).sum()),documents=int(sizes.sum())))
    return by,summary


def spec():
    return dict(software=sha(Path(__file__)),archive=sha(SIGN),background=sha(SETUP),text=LANG,
      publication=sha(Path(value_speechbank.__file__)),supersession=sha(Path(value_liveissue.__file__)),
      width=CEILING,reader=READER,span=[MIN_UNITS,MAX_UNITS],seed=SEED,seeds=list(SEEDS))


def prepare():
    tic=monotonic();cfg=spec()
    if INVENTORY.exists():assert read(INVENTORY)['spec']==cfg;return
    SECRET.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (SECRET/'exclusive.lock').open('a')as g:
        flock(g,LOCK_EX|LOCK_NB)
        database=articles();d,group=time_slices(database)
        print(utc(),'time filter',round(monotonic()-tic,1),flush=True)
        rows=reconstruct(database)
        save(ARCHIVE,rows)
        print(utc(),'restored',len(rows),round(monotonic()-tic,1),flush=True)
        adj=graph(rows)
        all_=adj|d
        if INDEX.exists():
            with np.load(INDEX,allow_pickle=False)as current:
                for k,v in all_.items():np.testing.assert_array_equal(current[k],v)
        else:save_npz(INDEX,**all_)
        os.chmod(INDEX,0o600)
        size=dict(documents=len(rows),fragments=len(adj['owner']),distinct=len(adj['vocabulary']))
        publish(INVENTORY,dict(spec=cfg,summary=size,scope=table(INVENTORY.with_suffix('.csv'),group),
                index=sha(INDEX),archive=sha(ARCHIVE),seconds=monotonic()-tic,utc=utc()))
        print(utc(),size,round(monotonic()-tic,1),flush=True)


@lru_cache(1)
def records():
    meta=read(INVENTORY)
    assert meta['spec']==spec()and meta['archive']==sha(ARCHIVE)
    with gzip.open(ARCHIVE,'rt')as fp:rows=[tuple(json.loads(x))for x in fp]
    assert len(rows)==meta['summary']['documents']
    return rows


@lru_cache(1)
def book():
    meta=read(INVENTORY)
    assert meta['spec']==spec()and meta['index']==sha(INDEX)
    with np.load(INDEX,allow_pickle=False)as g:d=dict(g)
    d['col']={k:i for i,k in enumerate(d['vocabulary'])}
    d['mat']=csr_matrix((d['freq'],d['cols'],d['ptr']),shape=(len(d['low']),len(d['col'])))
    d['mat'].sort_indices()
    return d


def docrows(t,i):
    z=book();a,b=z[t+'_ix'][i:i+2]
    return z[t+'_docs'][a:b]


def segment(j):
    d=book();text=records()[d['owner'][j]][1]
    return text[d['low'][j]:d['high'][j]]


def retrieve(j,limit=READER):
    # Extend around the hit only inside the same issue. Do not filter the context for desired words.
    d=book();i=int(d['owner'][j]);head,body=records()[i]
    lo=int(d['low'][j]);hi=int(d['high'][j])
    assert hi-lo<=limit
    start=max(0,min(lo-(limit-hi+lo)//2,len(body)-limit))
    end=min(start+limit,len(body))
    assert start<=lo<hi<=end
    return head,body[start:end],lo-start,hi-start


if __name__=='__main__':ArgumentParser().parse_args();prepare()

"""As-issued word postings for archive questions. Preserve editions, not overlapping fragments.

Only the documents explicitly admitted at a cutoff can affect counts or costs at that cutoff.
Token IDs are storage addresses. Dictionary sizes, global ranks and IDF never enter the policy.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_joincheck import DESK
from value_sensors import PORT,INVENTORY,merge,load as measurements
from value_archive import MARK as PRESS,archive,signature
from value_boardtext import INDEX as BOARD,documents as federal
from value_brief import ADAPTERS
from value_data import CACHE
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import value_archive,value_boardtext,value_brief,value_sensors
import re

SIGN=PORT/'publications.json'
PATH=CACHE/'dispatches/occurrences.npz'
TOKEN=re.compile(r"[a-z][a-z0-9]{1,32}",re.ASCII)
TIME_WORDS=frozenset(('utc am pm est cst cdt pst pdt edt gmt mon tue wed thu fri sat sun monday tuesday '
           'wednesday thursday friday saturday sunday jan feb mar apr may jun jul aug sep oct nov dec').split())
BLOCK=ENGLISH_STOP_WORDS|TIME_WORDS
MIN=8
MAX=128
WINDOW=DAY*14
TAU=DAY
TERMS=96


def tokens(text):
    return Counter(TOKEN.findall(text.lower()))


def articles():
    d=archive()
    for uid,r in d['views'].items():
        for ref in r['items']:
            doc=d['docs'][ref]
            route=doc['stream']
            assert doc['content']==signature(doc['body'])
            if route in ('zone','taf'):
                body=ADAPTERS[route](r,doc)
                if not body:continue
            else:body=doc['body']
            yield uid,r['cut'],doc,ref,body
    for uid,cut,doc,ref in federal():
        assert doc['content']==signature(doc['body'])
        yield uid,cut,doc,ref,doc['body']


def encode(counts,wordmap,indices,values,ptr):
    for w,n in sorted(counts.items()):
        indices.append(wordmap.setdefault(w,len(wordmap)))
        values.append(n)
    ptr.append(len(indices))


def build(f,records):
    vocabulary={};links={};subjects=defaultdict(list);seen=set()
    words={p:([],[],[0])for p in ('title','body')}
    unique=[];channels=[];publishers=[];times=[];chars=[];hashes=[];bases=[]
    for uid,cut,doc,ref,text in records:
        stamp=int(doc['ts']);assert 0<stamp<cut and text.strip()
        feed=doc['stream']
        fingerprint=signature(text)
        ident=digest([str(ref),doc['content'],stamp,doc['title'],fingerprint])
        if (uid,ident)in seen:continue
        seen.add((uid,ident))
        if ident not in links:
            for side,raw in (('title',doc['title']),('body',text)):
                encode(tokens(raw),vocabulary,*words[side])
            links[ident]=len(unique);unique.append(ident);times.append(stamp)
            channels.append(str(feed));publishers.append(str(doc['issuer']))
            chars.append(len(text));hashes.append(fingerprint);bases.append(str(ref))
        subjects[uid].append(links[ident])
    rows=[];starts=[0];ids=[];cuts=[]
    for t in TASKS:
        d=data(t)
        for j,uid in enumerate(d['ids']):
            ids.append(uid);cuts.append(int(d['times'][j]))
            group=subjects.get(uid,[])
            assert all(times[m]<cuts[-1]for m in group)
            rows.extend(group);starts.append(len(rows))
    assert set(subjects)<=set(ids)
    x=dict(ids=ids,cuts=cuts,indptr=starts,rows=np.asarray(rows,np.int32),refs=unique,
           publisher=publishers,channel=channels,time=times,length=chars,raw=bases,hashes=hashes,
           tokens=list(vocabulary))
    for side,(indices,values,ptr)in words.items():
        for k,v in zip(('col','val','ptr'),(indices,values,ptr),strict=True):x[side+'_'+k]=np.asarray(v,np.int32)
    if not f.exists():save_npz(f,**x)
    else:
        with np.load(f,allow_pickle=False)as prior:
            for k,v in x.items():np.testing.assert_equal(v,prior[k])
    return dict(channels=dict(Counter(channels)),documents=len(unique),views=len(rows),tokens=len(vocabulary))


def matrix(d,which):
    n=len(d['refs']);m=len(d['tokens'])
    x=csr_matrix(tuple(d[which+'_'+k]for k in ('val','col','ptr')),shape=(n,m))
    x.sort_indices()
    return x


def settings():
    return dict(script=sha(Path(__file__)),clock=sha(SETUP),admitted=sha(PRESS),federal=sha(BOARD),
      packages=[sha(Path(v.__file__))for v in (value_archive,value_boardtext,value_brief)],
      seed=SEED,seeds=list(SEEDS),max_age=WINDOW,decay=TAU,pattern=TOKEN.pattern)


def run():
    cfg=settings();tic=monotonic()
    if SIGN.exists():
        assert read(SIGN)['cfg']==cfg and read(SIGN)['file']==sha(PATH)
        return
    assert not (OUT/'frozen.json').exists()
    out=build(PATH,articles())
    publish(SIGN,dict(cfg=cfg,summary=out,file=sha(PATH),utc=utc(),seconds=monotonic()-tic))
    print(utc(),out,round(monotonic()-tic,2))


@lru_cache(1)
def source():
    f=read(SIGN)
    assert f['cfg']==settings()and f['file']==sha(PATH)
    with np.load(PATH,allow_pickle=False)as fd:d=dict(fd)
    d['index']={k:j for j,k in enumerate(d['ids'])}
    d['col']={k:j for j,k in enumerate(d['tokens'])}
    d['channel']=d['channel'].astype(str)
    d['tokens']=d['tokens'].astype(str)
    for side in ('body','title'):d[side]=matrix(d,side)
    return d


def ids(d,uid,cut):
    j=d['index'][uid]
    assert d['cuts'][j]==cut
    rows=d['rows'][d['indptr'][j]:d['indptr'][j+1]]
    assert np.all(d['time'][rows]<cut)
    return rows[(cut-d['time'][rows])<=WINDOW]


@lru_cache(8)
def layout(t):
    d=source();u=data(t)
    return [ids(d,uid,clock)for uid,clock in zip(u['ids'],u['times'],strict=True)]


def weights(stamps,cut):
    delta=cut-stamps
    assert np.all(delta>0)
    if not len(delta):return np.empty(0)
    v=np.exp(-(delta-delta.min())/TAU)
    return v/v.sum()


@lru_cache(70)
def transfer(t,channel):
    d=source();u=data(t)
    clock=u['times'];references=[];available=[];lengths=[];ptr=[0];loc=[];wt=[]
    for stamp,rows in zip(clock,layout(t),strict=True):
        if channel!='*':rows=rows[d['channel'][rows]==channel]
        ts=d['time'][rows];w=weights(ts,stamp)
        loc.extend(rows.tolist());wt.extend(w.tolist());ptr.append(len(wt))
        available.append(int(ts.max())if len(ts)else 0)
        references.append(digest(sorted(d['refs'][rows].tolist()))if len(rows)else '')
        lengths.append(int(d['length'][rows].sum()))
    indices=np.asarray(loc,dtype=np.int32)
    rows,columns=np.unique(indices,return_inverse=True)
    mapping=csr_matrix((np.asarray(wt),columns,np.array(ptr)),shape=(len(clock),len(rows)))
    ix=np.array(available)
    np.testing.assert_allclose(mapping.sum(axis=1).A1,(ix>0).astype(float))
    return dict(rows=rows,weight=mapping,at=ix,id=np.asarray(references),
                count=np.diff(ptr),chars=np.array(lengths))


def channels(t,h):
    d=source();c=Counter()
    for i in h['ix']:c.update(set(d['channel'][layout(t)[i]].tolist()))
    return tuple(k for k in sorted(c)if c[k]>=MIN)


def vocabulary(t,key,h):
    m=transfer(t,key);d=source()
    # First restrict to the past; only then count or tie-break by literal spelling.
    tr=m['weight'][h['ix']]
    docs=m['rows'][np.unique(tr.indices)]
    count=d['body'][docs].getnnz(axis=0)
    ok=[j for j in np.flatnonzero(count>=MIN)if d['tokens'][j]not in BLOCK]
    return sorted(ok,key=lambda j:(-int(count[j]),str(d['tokens'][j])))[:MAX]


def evidence(t,key,cols,side='body'):
    m=transfer(t,key);d=source()
    x=d[side][m['rows']][:,cols].astype(float)
    x.data[:]=1.
    data_=(m['weight']@x).toarray()
    data_[m['at']==0]=np.nan
    return data_


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()

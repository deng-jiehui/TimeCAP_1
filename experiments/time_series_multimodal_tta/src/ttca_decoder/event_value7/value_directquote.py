"""One dated passage per request. Only current, admissible documents affect word weights."""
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
from value_passagebank import (ROOT,SECRET,INVENTORY,ARCHIVE,INDEX,CEILING,READER,STARTS,MAX_AGE,
       tokens,key,terms,records,book,docrows,segment,retrieve)
import value_passagebank
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from value_phraseplanseq import (FIRST,LESSONS,WRITER,SIGNED,ASK,MISTAKE,SHAM,COLD,ACTOR,MECHANICAL,RAW,STANDARD,
       OPTIONS,USE,DISPLAY,EXAMPLE,NEEDS,focus,lessons,phrases,early,residual,targets,resolve)
import value_phraseplanseq

FILES=ROOT/'first'
CLAIM=FILES/'observed'
CATEGORIES=(*ACTOR,MECHANICAL,RAW,STANDARD)
PARTS=(TRAIN,*PHASES)
K1=1.2
B=.75
WINDOW=DAY
WORK=('segment','document','matched','words','score','rarity','age')
EMPTY='unfilled'


def scope(entries,t):
    return [dict(task=t,topic=j,role=r['kind'],focus=r['focus'],arm=k,**a)
        for j,r in lessons()[t].items()for k,a in entries[j].items()]


def assigned(t):return scope(phrases()[t],t)


def active(documents,fields):
    begin=fields['begin']
    present=documents[begin[documents+1]>begin[documents]]
    if not len(present):return present,np.zeros(0,int)
    return present,np.concatenate([np.arange(begin[j],begin[j+1])for j in present])


def query_matrix(entries,fields):
    col=fields['col']
    indices=np.array(sorted({col[w]for h in entries for w in h['words']if w in col}),int)
    projection={k:i for i,k in enumerate(indices)}
    matrix=np.zeros((len(indices),len(entries)))
    for j,w in enumerate(entries):
        for term in set(w['words']):
            if term in col:matrix[projection[col[term]],j]=1.
    return indices,matrix


def scores(counts,projection,size,age):
    # TF-IDF depends only on the current eligible set. Frequency is across fragments at this instant.
    n,k=counts.shape
    nn=(counts>0).astype(float)
    mass=nn.sum(0)
    idf=np.log1p((n-mass+.5)/(mass+.5))
    denominator=K1*((1.-B)+B*size/max(1.,size.mean()))
    tf=(K1+1.)*counts/(counts+denominator[:,None])
    covered=nn@projection
    logrank=(tf*idf[None])@projection
    rank=logrank*np.log1p(covered)/(1.+age[:,None]/WINDOW)
    return rank,covered,logrank


def allocate(n,m):
    return {tag:np.full((n,m),-1,int)if tag in ('segment','document')else np.zeros((n,m),float)for tag in WORK}


def issues(t,s,requests):
    z=state(t,s);db=book();source=articles()
    out=allocate(len(z['ix']),len(requests))
    if not requests:return out
    columns,project=query_matrix(requests,db)
    if not len(columns):return out
    scope=np.array([len(set(r['words']))for r in requests])
    out['words'][:]=scope[None]
    # Splitting sparse matrices after the rows avoids gathering future corpus statistics for any request.
    for ix,original in enumerate(z['ix']):
        documents=docrows(t,original)
        _,ids=active(documents,db)
        if not len(ids):continue
        owner=db['owner'][ids]
        delta=z['times'][ix]-source['time'][owner]
        assert np.all((delta>0)&(delta<=MAX_AGE))
        freq=db['mat'][ids][:,columns].toarray().astype(float)
        q,n,r=scores(freq,project,db['length'][ids],delta)
        col=q.argmax(0);j=np.where(q[col,np.arange(len(col))]>0)[0]
        match=col[j];out['segment'][ix,j]=ids[match]
        out['document'][ix,j]=owner[match]
        out['age'][ix,j]=delta[match]
        for k,field in [('score',q),('matched',n),('rarity',r)]:
            out[k][ix,j]=field[match,j]
    return out


def validate(t,s,requests,d):
    z=state(t,s);info=articles();db=book()
    assert all(x.shape==(len(z['ix']),len(requests))for x in d.values())
    j=d['document'];ok=(j>=0)
    np.testing.assert_array_equal(ok,d['segment']>=0)
    np.testing.assert_array_equal(ok,d['matched']>0)
    np.testing.assert_array_equal(db['owner'][d['segment'][ok]],j[ok])
    assert (d['age'][ok]>0).all()and (d['matched']<=d['words']).all()
    for i,k in enumerate(z['ix']):
        docs=j[i,ok[i]]
        assert set(docs)<=set(docrows(t,k))and np.all(info['time'][docs]<z['times'][i])
        np.testing.assert_array_equal(d['age'][i,ok[i]],z['times'][i]-info['time'][docs])


def settings(s):
    return dict(code=sha(Path(__file__)),corpus=sha(INVENTORY),queries=sha(SIGNED),stage=s,k1=K1,
             b=B,decay=WINDOW,publication=sha(SIGN),seed=SEED,seeds=list(SEEDS),readout=READER,
             prompts=sha(Path(value_phraseplanseq.__file__)))


def mark(s):return CLAIM/s/'complete.json'


def build(s):
    tic=monotonic();cfg=settings(s);f=mark(s)
    if f.exists():assert read(f)['spec']==cfg;return
    pack={};rows=[];n=0
    for t in TASKS:
        ctrl=f.parent/(t+'.json');file=ctrl.with_suffix('.npz');query=assigned(t)
        if not ctrl.exists():
            x=issues(t,s,query)
            validate(t,s,query,x)
            if file.exists():
                with np.load(file,allow_pickle=False)as prev:
                    for k,v in x.items():np.testing.assert_array_equal(prev[k],v)
            else:save_npz(file,**x)
            publish(ctrl,dict(spec=cfg,items=query,cache=sha(file)))
        meta=read(ctrl)
        assert meta['spec']==cfg and meta['cache']==sha(file)and query==meta['items']
        with np.load(file,allow_pickle=False)as g:d=dict(g)
        validate(t,s,query,d)
        pack[t]=sha(ctrl)
        count=sum(sum(len(np.unique(r[r>=0]))for r in d[k])for k in ['segment'])
        n+=count
        for i,e in enumerate(query):
            ok=d['segment'][:,i]>=0
            rows.append(dict(task=t,index=i,method=e['arm'],topic=e['topic'],valid=e['status'],
                   n=len(ok),hit=int(ok.sum()),terms=len(e['words']),matched=float(d['matched'][:,i].sum())))
        print(utc(),t,len(query),count,n,round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,hashes=pack,exhaustive=n,summary=table(f.with_suffix('.csv'),rows),
                 utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def load(t,s):
    f=mark(s);x=read(f)
    note=f.parent/(t+'.json');d=read(note);file=note.with_suffix('.npz')
    assert x['spec']==settings(s)and d['spec']==x['spec']and x['hashes'][t]==sha(note)
    assert sha(file)==d['cache']
    with np.load(file,allow_pickle=False)as raw:a=dict(raw)
    validate(t,s,d['items'],a)
    return d['items'],a


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PARTS,nargs='+')
    for s in p.parse_args().stage:build(s)

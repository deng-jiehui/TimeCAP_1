"""Recover the terms inside the exact earlier receipts without resampling the discussions."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re
from value_data import CACHE
from value_actionloss import partitions
from value_speechbank import BLOCK
from value_forumposts import FINAL
from value_entrant import informative
from scipy.sparse import csr_matrix
import value_forumposts

ROOT=OUT/'continuation'
LOCAL=CACHE/'continuation'
STEP=256
PLAINWORDS=re.compile('[a-z]{3,24}$')
PREP=TRAIN
VALID=STAGES
MENTIONS=USUAL


def marker(s):return ROOT/s/'tokens.json'


def settings(s):
    return dict(stage=s,version=sha(Path(__file__)),archive=sha(fresh(s)),table=sha(INDEX),
      base=sha(FINAL),rng=SEED,seeds=list(SEEDS),limit=MENTIONS,
      files=[sha(Path(m.__file__))for m in (value_streamtext,value_liveissue,value_topicviews,value_forumposts)])


def text_ok(w):
    return bool(PLAINWORDS.fullmatch(w) and w not in BLOCK and w not in value_topicviews.BLACKLIST)


def recover(keys,d,clock,c,q,shared):
    ids=np.full((len(clock),len(keys),USUAL),-1,np.int32)
    for j,row in enumerate(keys):
        if row['channel']!=CROWD or row['side']!=PLAIN:continue
        words=tuple(row['words'])
        for i in np.flatnonzero(d['hit'][:,j]):
            cut=int(clock[i]);tag=(cut,words)
            if tag not in shared:
                x=match(c,q,cut,None if words==LATEST else ' '.join(words))
                assert len(x) and np.all(q['at'][x]<cut)
                shared[tag]=x
            x=shared[tag]
            assert len(x)==d['bill'][i,j] and x[0]==d['latest'][i,j] and x[-1]==d['id'][i,j]
            assert q['at'][x[0]]==d['at'][i,j]<cut
            np.testing.assert_allclose(panel(q['at'][x],q['vote'][x],cut)[2],d['raw'][i,j,2],
                  atol=1.e-6)
            ids[i,j,:len(x)]=x
    return ids


def terms(ids,q,db):
    used=np.unique(ids)
    used=used[used>=0]
    inverse={int(x):j for j,x in enumerate(q['seq'][used])}
    assert len(inverse)==len(used)
    buf=[None]*len(used);vocab={}
    for i in range(0,len(used),STEP):
        x=q['seq'][used[i:i+STEP]].tolist()
        sql='SELECT seq,available,body FROM comments WHERE seq IN ('+','.join('?'*len(x))+') ORDER BY seq'
        for seq,when,text in db.execute(sql,x):
            pos=inverse[seq]
            assert q['at'][used[pos]]==when and buf[pos]is None
            items=sorted(set(w for w in lexical(tokenized(text))if text_ok(w)))
            buf[pos]=[vocab.setdefault(w,len(vocab))for w in items]
    assert not any(x is None for x in buf)
    ptr=np.r_[0,np.cumsum(list(map(len,buf)))].astype(np.int32)
    idx=np.asarray([j for group in buf for j in group],np.int32)
    return dict(uid=used,index=idx,ptr=ptr,vocabulary=np.array(list(vocab),str))


def build(s):
    start=monotonic();m=marker(s);cfg=settings(s)
    folder=LOCAL/s;folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    if m.exists():assert read(m)['spec']==cfg;return
    refs={};shared={};parts=[]
    with open_terms()as(c,q),connection()as db:
        for t in TASKS:
            keys,_,_,d,_=combine(t,s);clock=state(t,s)['times']
            f=folder/(t+'.npz');sig=folder/(t+'.json')
            if not sig.exists():
                ids=recover(keys,d,clock,c,q,shared)
                if not f.exists():save_npz(f,ids=ids)
                else:
                    with np.load(f,allow_pickle=False)as g:np.testing.assert_array_equal(g['ids'],ids)
                publish(sig,dict(spec=cfg,hash=sha(f)))
            entry=read(sig);assert entry['spec']==cfg and entry['hash']==sha(f)
            with np.load(f,allow_pickle=False)as g:x=g['ids']
            parts.append(np.unique(x));refs[t]=sha(sig)
            print(utc(),s,t,np.sum(x>=0),len(parts[-1]),round(monotonic()-start,2),flush=True)
        raw=terms(np.concatenate(parts),q,db)
        blob=folder/'tokens.npz'
        if not blob.exists():save_npz(blob,**raw)
        else:
            with np.load(blob,allow_pickle=False)as g:
                for k,v in raw.items():np.testing.assert_array_equal(g[k],v)
        publish(m,dict(spec=cfg,refs=refs,blob=sha(blob),size=len(raw['uid']),
                    vocabulary=len(raw['vocabulary']),seconds=monotonic()-start,utc=utc()))
        print(utc(),s,len(raw['uid']),len(raw['vocabulary']),round(monotonic()-start,2),flush=True)


@lru_cache(3)
def catalogue(s):
    note=read(marker(s));f=LOCAL/s/'tokens.npz'
    assert note['spec']==settings(s) and note['blob']==sha(f)
    with np.load(f,allow_pickle=False)as g:
        vocab=g['vocabulary'];v=g['index'];ptr=g['ptr'];u=g['uid']
    table=csr_matrix((np.ones(len(v),np.float32),v,ptr),shape=(len(u),len(vocab)))
    return u,vocab,table


@lru_cache(8)
def orders(t,s):
    f=LOCAL/s/(t+'.npz');sig=f.with_suffix('.json')
    assert read(marker(s))['refs'][t]==sha(sig)and read(sig)['hash']==sha(f)
    with np.load(f,allow_pickle=False)as g:return g['ids']


def position(t,s,col,fee=None):
    ids=orders(t,s)[:,col]
    present=ids>=0
    if fee is not None:
        assert (fee>=0).all()and (present.sum(1)>=fee).all()
        present&=np.arange(USUAL)[None,:]<fee[:,None]
    u,vocab,x=catalogue(s)
    rows,slot=np.where(present)
    p=u.searchsorted(ids[rows,slot])
    np.testing.assert_array_equal(u[p],ids[rows,slot])
    return vocab,x,rows,p


def counts(t,s,d,row,j,fee=None):
    keep=d['hit'][:,j].copy()
    n=len(keep)
    if fee is not None:keep&=fee>0
    if row['channel']==DESK:
        z=press();ids=d['id'][keep,j]
        assert (ids>=0).all()
        matrix=csr_matrix((np.ones(len(ids)),(np.flatnonzero(keep),ids)),shape=(n,len(z['refs'])))
        return z['tokens'],matrix@z[PLAIN],keep
    assert row['channel']==CROWD
    names,terms_,r,p=position(t,s,j,fee)
    panel=csr_matrix((np.ones(len(r)),(r,p)),shape=(n,terms_.shape[0]))
    np.testing.assert_array_equal(panel.getnnz(1),d['bill'][:,j]if fee is None else fee)
    return names,panel@terms_,keep


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stages',nargs='+',choices=VALID)
    for arg in parser.parse_args().stages:build(arg)

"""Posting lists for generated phrases. Prior postings are reused verbatim across rounds."""
from value_data import (OUT,CACHE,TASKS,SPEC,SETUP,SEED,SEEDS,DAY,Path,read,sha,digest,publish,
    np,training,save_npz,monotonic,utc,ArgumentParser,table,defaultdict,Counter,lru_cache)
from value_validity import prior,informative,STAMP,CLOSE,PHASES,state,origin,PRIMARY,PRIOR
from value_regional import period,before,PHASE1,PHASE2,EFFECTS,CHUNK
from value_speechbank import articles,signature,source,layout,BLOCK,SIGN
from itertools import chain,product
from hashlib import sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import gzip,re,os,json
import value_speechbank,value_validity,value_regional
from value_concordance import HERE,DOCS,CATALOGUE,WORDS,MAX_WORDS,normalize,parse,corpus,reduce_group,windows
from value_validity import controls
from value_purchases import ENOUGH
from scipy.sparse import csr_matrix
import value_concordance
from value_cuebook import (LEADS,POS,NEG,SIGNS,ACTOR,SHAM,OPEN,AUTO,STYLES,PERIOD,TOPICS,TOTAL,
                           key,panel,alphabet,dates,incidence,stable)
from value_editor import context
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
import value_cuebook,value_editor,value_seek,value_recipe
from value_phraseplan import (PLAN,RETURNS,SUBJECT,LANGUAGE,FORMS,ROUND1,ROUND2,NO,ASK,ERROR,
    OPTIONS,MANNER,slots,file,actions,arrange)
import value_phraseplan

PATH=HERE/'spans'
BODY='body'
HEADER='header'
SIDES=(HEADER,BODY)
AGE='age'
DELAY='delayed'
SHIFT=DAY
GAP=1.e-9


def document(tokens,requested):
    # Space boundaries implement exact normalized word matches.
    body=' '+tokens+' '
    return [j for word in set(tokens.split()).intersection(requested)
           for j,w in requested[word]if w in body]


def collect(terms):
    lookup=defaultdict(list)
    for j,t in enumerate(terms):
        assert parse(t)==t
        lookup[t.split()[0]].append((j,' '+t+' '))
    library=corpus()
    target={a:np.zeros((len(library),len(terms)),bool)for a in SIDES}
    if terms:
        for i,row in enumerate(library):
            for a,text in zip(SIDES,row,strict=True):
                col=document(text,lookup)
                if col:target[a][i,col]=True
    return dict(terms=np.array(terms,str),**target)


def terms(stage):
    return sorted({p for t in TASKS for c,s in slots(t)for style in MANNER
                  for group in arrange(t,stage,style,c,s)for p in group})


def path(stage):return PATH/(stage+'.json')


def cfg(stage):
    return dict(code=sha(Path(__file__)),source=sha(CATALOGUE),stage=stage,
        earlier=None if stage==ROUND1 else sha(path(ROUND1)),proposals=[sha(file(stage,k))for k in FORMS],
        builder=sha(Path(value_phraseplan.__file__)),lead=sha(LEADS),clock=PERIOD,seed=SEED,seeds=list(SEEDS))


def publish_index(stage):
    tic=monotonic();f=path(stage);a=f.with_suffix('.npz')
    if f.exists():lookup(stage);return
    x=terms(stage)
    older=[]if stage==ROUND1 else list(lookup(ROUND1)['terms'])
    fresh=sorted(set(x)-set(older))
    print(utc(),stage,len(fresh),'new',len(x)-len(fresh),'prior',flush=True)
    entry=collect(fresh)
    if a.exists():
        with np.load(a,allow_pickle=False)as h:
            for key_,v in entry.items():np.testing.assert_array_equal(h[key_],v)
    else:save_npz(a,**entry)
    publish(f,dict(spec=cfg(stage),new=len(fresh),reused=len(x)-len(fresh),evidence=sha(a),
           present={a:int(u.any(axis=0).sum())for a,u in entry.items()if a in SIDES},
           seconds=monotonic()-tic,utc=utc()))
    print(utc(),stage,read(f)['present'],round(monotonic()-tic,2),flush=True)


@lru_cache(2)
def lookup(stage):
    f=path(stage);d=read(f);a=f.with_suffix('.npz')
    assert d['spec']==cfg(stage)and d['evidence']==sha(a)
    with np.load(a,allow_pickle=False)as h:out=dict(h)
    if stage==ROUND2:
        b=lookup(ROUND1)
        out={k:np.concatenate([b[k],v],axis=-1)for k,v in out.items()}
    out['index']={w:j for j,w in enumerate(out['terms'])}
    assert len(out['index'])==len(out['terms'])
    return out


def series(t,z,stage,mode=BODY):
    # The retrospective search engine can count documents, but returns at most one excerpt, from
    # the freshest matching document. A zero-hit response never changes a probability.
    seq=dates(t,z)
    if mode==DELAY:
        stamps=source()['time']
        seq=[tuple(j for j in ids if stamps[j]+SHIFT<clock)for clock,ids in zip(z['times'],seq,strict=True)]
    docs,w=incidence(seq,z['times'])
    p=lookup(stage)
    mat=p[HEADER if mode==HEADER else BODY]
    return seq,docs,w,mat,p['index']


def retrieve(z,info,forms,mode=BODY):
    seq,docs,w,mat,index=info
    cols=sorted({index[f]for f in forms})
    ok=np.any(mat[:,cols],axis=1)
    fraction=w@ok[docs].astype(float)
    receipt=np.array([next((i for i in row if ok[i]),-1)for row in seq],int)
    hit=receipt>=0
    assert np.array_equal(hit,fraction>0.)
    ts=source()['time'][receipt]
    age=np.where(hit,z['times']-ts,0)
    assert (age[hit]>0).all()
    x=np.sqrt(fraction)
    if mode==AGE:x=np.exp(-age/(2.*PERIOD))*hit
    assert (x>=0.).all() and x.max()<=1.+GAP
    return dict(rate=x,receipt=receipt,age=age)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=EFFECTS)
    publish_index(p.parse_args().stage)

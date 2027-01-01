"""One field per retrieval. The catalogue and transforms are common to all target clocks.

The extra delay applies only to the new daily chart source; this is an availability sensitivity.
Each older bulletin keeps its incumbent release, issue identity and deadline.
"""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices

HOME=WHERE/'desk'
RULES=('recent','delayed')
CURRENT,CAUTION=RULES
EURO='regional closing series'
DAYS=(1,5,20)
MIN=16
COLUMNS=['level']+[g+' '+str(x)+' session change' for x in DAYS for g in ('signed','absolute')]
EFFECTS=('first','adapt')
PHASE1,PHASE2=EFFECTS
ASSIGN=(BASE,*PHASES)
CHUNK=16


def period(t):
    h=prior(t)
    start=len(state(t,'early')['ix'])
    mid=(len(h['ix'])+start)//2
    stop=len(h['ix'])
    while mid<stop and h['times'][mid]==h['times'][mid-1]:mid+=1
    groups=(np.arange(start),np.arange(start,mid),np.arange(mid,stop))
    # The examples used to revise a proposal must have settled before it is tried.
    for i,j in zip(groups,groups[1:]):
        assert h['times'][i[-1]]<h['times'][j[0]]
    return groups


def before(t,phase):
    h=prior(t)
    older,update,check=period(t)
    cut=h['times'][update[0]if phase==PHASE1 else check[0]]
    indices=np.flatnonzero(h['end']<cut)
    assert indices.max()<(update[0]if phase==PHASE1 else check[0])
    return indices


def features(px,j):
    x=[px[j]]
    for d in DAYS:
        r=100.*np.log(px[j]/px[j-d])
        x.extend([r,abs(r)])
    return np.column_stack(x)


def new_entries(times,rule):
    for k,desc in LIST.items():
        arr=raw()[k]
        days=arr[:,0].astype(np.int64);px=arr[:,1]
        lag=0 if rule==CURRENT else LATER
        j,ok=positions(days,times,lag)
        x=np.full((len(j),len(COLUMNS)),np.nan)
        x[ok]=features(px,j[ok])
        at=np.where(ok,days[j]+DELAY+lag,0)
        refs=np.full(len(j),'','U64')
        refs[ok]=[digest([k,int(days[q]),arr[q-max(DAYS):q+1].tolist()])for q in j[ok]]
        yield dict(source=EURO,issuer=k.upper(),subject=desc,fields=COLUMNS),x,at,refs


def clauses(t):
    for q in collection(t):
        kind=q['kind']
        if kind not in (POINT,AERO,PAPER):continue
        assert q['cost']==1
        z=q['target_peak']
        if kind==PAPER:
            fields=['word frequency '+word for word in q['vocab']]
        else:
            fields=[str(w)+' peak'for w in q['vocab']]+[str(w)+' coverage'for w in q['vocab']]
            z=np.column_stack([z,q['target_length']])
            if kind==POINT:
                fields.extend(['maximum precipitation probability','forecast precipitation total'])
                z=np.column_stack([z,q['target_gain'],q['target_value']])
        yield dict(source=kind,issuer=q['issuer'],subject='',fields=fields),z,q['at'],q['refs']


def spec(rule):
    return dict(code=sha(Path(__file__)),older=sha(NOTE),additional=sha(SIGN),days=list(DAYS),rule=rule,
        dependencies=[sha(Path(m.__file__))for m in (value_euroclose,value_facets,value_validity)],
        delay=0 if rule==CURRENT else LATER,seed=SEED,setup=sha(SETUP),negative=sha(STAMP))


def allocate(t,rule):
    u=data(t);n=len(u['ids'])
    catalogue=[];stamps=[];receipt=[];matrix=[];offer=[]
    for j,(source,x,at,refs)in enumerate(chain(clauses(t),new_entries(u['times'],rule))):
        assert x.shape==(n,len(source['fields']))and at.shape==refs.shape==(n,)
        seen=at>0
        assert (at[seen]<u['times'][seen]).all()
        assert (seen==(refs!='')).all()
        assert not np.any(np.isfinite(x[~seen]))
        stamps.append(at);receipt.append(refs)
        offer.extend([j]*x.shape[1])
        matrix.append(x)
        catalogue.append(source)
    return dict(ix=np.arange(n),ids=u['ids'],cut=u['times'],value=np.column_stack(matrix),
          receipt=np.column_stack(receipt),stamp=np.column_stack(stamps),offer=np.asarray(offer)),catalogue


def mark(rule):return HOME/rule/'complete.json'


def build(rule):
    tic=monotonic();cfg=spec(rule);dest=mark(rule)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    files={};rows=[]
    for t in TASKS:
        sig=dest.parent/(t+'.json');f=sig.with_suffix('.npz')
        if not sig.exists():
            a,book=allocate(t,rule)
            if f.exists():
                with np.load(f,allow_pickle=False)as prev:
                    for k,v in a.items():np.testing.assert_array_equal(prev[k],v)
            else:save_npz(f,**a)
            publish(sig,dict(spec=cfg,catalogue=book,file=sha(f)))
        meta=read(sig);assert meta['spec']==cfg and meta['file']==sha(f)
        files[t]=sha(sig)
        with np.load(f,allow_pickle=False)as fd:
            offer=fd['offer'];when=fd['stamp']
            for s in ASSIGN:
                z=prior(t)if s==BASE else state(t,s)
                at=when[z['ix']]
                use=[k for k,row in enumerate(meta['catalogue'])if row['source']==EURO]
                rows.append(dict(task=t,stage=s,rule=rule,n=len(z['ix']),fields=len(offer),
                   menu=at.shape[1],hits=int((at[:,use]>0).sum()),missing=int((at[:,use]==0).sum()),
                   today=int(np.sum((at[:,use]>0)&((at[:,use]//DAY)==(z['times'][:,None]//DAY))))))
    publish(dest,dict(spec=cfg,files=files,table=table(dest.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
    print(rule,sum(q['hits']for q in rows),sum(q['missing']for q in rows),round(monotonic()-tic,2))


@lru_cache(14)
def desk(t,rule=CURRENT):
    dest=mark(rule);sig=dest.parent/(t+'.json');f=sig.with_suffix('.npz')
    assert read(dest)['spec']==spec(rule)and read(dest)['files'][t]==sha(sig)
    d=read(sig);assert sha(f)==d['file']
    with np.load(f,allow_pickle=False)as fd:
        np.testing.assert_array_equal(fd['ids'],data(t)['ids'])
        return {k:fd[k]for k in fd},d['catalogue']


def cards(t):
    d,menu=desk(t)
    return [dict(field=name,issuer=r['issuer'],source=r['source'],subject=r['subject'],offer=j)
                for j,r in enumerate(menu)for name in r['fields']]


if __name__=='__main__':
    p=ArgumentParser();p.parse_args()
    for rule in RULES:build(rule)

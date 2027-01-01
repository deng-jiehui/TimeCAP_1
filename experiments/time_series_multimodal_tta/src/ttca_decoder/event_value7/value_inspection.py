"""Forward evaluation of candidate purchases on already settled training history.

The first block proposes the question. The second supplies counterfactual losses for review.
No result in the later calibration or review period enters this bank.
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
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_outline import (HOME,STAGE,PROMPTS,TABLE,THEMES,BRIEFS,PRIOR,PAPERS,CONTEXT,SUBJECTS,ADVICE,
            keys,title,combined,describe,advice,shortlist,samples,FORMAT,ask,tag,jobs,parse,direct)
from value_precursor import vi,query as vectorize,storage,signature,META,DB,Vectors,sqlite3,closing
from value_voices import heading as oldheading,words as oldwords
from value_witnesses import entries as oldentries
from value_speechbank import TOKEN,BLOCK
import value_outline,value_precursor,value_voices
from value_earmarks import (EXTRA,MODES,RESOLUTION,labels,issued,tokens,joined,Search,
        docs,texts,publish_,match_literal,overlap,receipt)
import value_earmarks

TRAIN=HOME/'experiences'
FORECAST='fit'
HISTORY='cal'
INFO=TRAIN/'complete.json'
BATCH=128
POS=1.e-12
FIRST=1
NARROW=4
BROADER=16
ALPHA=1.
ARTIFICIAL=('open','cards','wrong','lesson','question','distinction')
VARIATIONS=('unconditional','conditional','combined')


def score(y,p):
    return .5*(np.sum(p*p,axis=-1)-2.*np.take_along_axis(p,y[:,None,None],axis=2)[:,:,0]+1.)


def predicted(z,p):
    return (z['off'].mean(0)[:,None,:]+z['slope'].mean(0)[:,None,:]*p).argmax(-1)


def assess(z,q,a,p,y,ok):
    ref=predicted(z,p[:,None,:])
    pred=predicted(z,q)
    bp=score(y,p[:,None,:])
    brier=bp-score(y,q)
    base=p[np.arange(len(y)),y,None]
    actual=np.take_along_axis(q,y[:,None,None],axis=-1)[:,:,0]
    log=np.log(np.maximum(POS,actual))-np.log(np.maximum(POS,base))
    same=pred==ref
    hit=(pred==y[:,None])&~same
    wrong=(ref==y[:,None])&~same
    active=(q!=p[:,None,:]).any(-1)
    assert not np.any(active&~ok)
    answer=matrix(p.shape[-1])[a].sum(0)
    assert np.all(np.abs(log[answer[y]==0])<1.e-12)
    return dict(likelihood=log.sum(0),variance=(log**2).sum(0),brier=brier.sum(0),
         brier_var=(brier**2).sum(0),fix=hit.sum(0),harm=wrong.sum(0),n=ok.sum(0),active=active.sum(0),
         neutral=np.sum(~same&~hit&~wrong,axis=0),pos=np.sum(brier>POS,axis=0),
         neg=np.sum(brier<-POS,axis=0))


def statements(t,space):
    fields,d=load(t,FORECAST)
    z=state(t,FORECAST)
    p=z['p'].mean(0);signed=d[space][len(d['at']):];ok=d['visible'][len(d['at']):]
    beta=d[space+'_gain'];y=training(t)[z['ix']]
    assert np.max(z['end'])<limit(t,HISTORY)
    naive=d[space+'_score']
    assert beta.shape[0]==len(fields)and signed.shape==(len(y),len(fields))
    out=defaultdict(list)
    for a in range(beta.shape[1]):
        local=defaultdict(list)
        for b in range(0,len(fields),BATCH):
            js=np.arange(b,min(len(fields),b+BATCH))
            shifts=signed[:,js]*beta[None,js,a]
            x=move(p[:,None,:],a,np.where(ok[:,js],shifts,0.))
            for k,v in assess(z,x,a,p,y,ok[:,js]).items():local[k].append(v)
        for k,v in local.items():out[k].append(np.concatenate(v))
    return {k:np.stack(v,axis=1)for k,v in out.items()}|dict(suggest=naive)


def recipe():
    return dict(code=sha(Path(__file__)),inputs=sha(indexed(FORECAST)),screen=sha(STAMP),
       feedback=sha(indexed(HISTORY)),stage=FORECAST,last=HISTORY,batch=BATCH,seed=SEED,seeds=list(SEEDS),
       time={t:int(limit(t,HISTORY))for t in TASKS},
       modules=[sha(Path(m.__file__))for m in (value_assimilate,value_partition)])


def build():
    tic=monotonic();f=INFO;params=recipe()
    if f.exists():
        for t in informative():paid(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        if t not in informative():continue
        dest=TRAIN/(t+'.json');q=dest.with_suffix('.npz')
        if not dest.exists():
            h,z=history(t,HISTORY);old=state(t,FORECAST)
            assert set(old['ids'])<=set(h['ids'])
            pack=dict(ids=old['ids'])
            for kind in (MEAN,MARGINAL):
                pack.update({kind+'_'+k:v for k,v in statements(t,kind).items()})
            if not q.exists():save_npz(q,**pack)
            else:
                with np.load(q,allow_pickle=False)as f0:
                    for k,v in pack.items():np.testing.assert_equal(v,f0[k])
            publish(dest,dict(config=params,file=sha(q),utc=utc()))
        r=read(dest)
        assert r['config']==params and r['file']==sha(q)
        files[t]=sha(dest);print(utc(),t,round(monotonic()-tic,1))
    publish(f,dict(config=params,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def paid(t):
    f=INFO;common=read(f);p=TRAIN/(t+'.json');d=read(p);q=p.with_suffix('.npz')
    assert d['config']==common['config']==recipe()and sha(p)==common['files'][t]and d['file']==sha(q)
    with np.load(q,allow_pickle=False)as fd:values=dict(fd)
    np.testing.assert_equal(values['ids'],state(t,FORECAST)['ids'])
    return values


@lru_cache(84)
def rewards(t,mode=MEAN):
    data_=paid(t);_,st=load(t,HISTORY)
    deets={k[len(mode)+1:]:v for k,v in data_.items()if k.startswith(mode+'_')}
    delta=deets['likelihood'];f=deets['fix']-deets['harm'];b=deets['brier']
    x=st[mode+'_by_score'];a=deets['suggest']
    margin=np.abs(x).min(0)*(np.sign(x[0])==np.sign(x[1]))*(np.sign(a)==np.sign(x[0]))
    # Dual evidence: two nonoverlapping sets of outcomes have aligned partial associations,
    # and an unchanged earlier coefficient increased proper score *when actually applied*.
    credible=(margin>0.)&(delta>0.)&(b>0.)&(deets['n']>=MINIMUM)&(st[mode+'_by_n'].min(0)>=MINIMUM)
    reward=(np.maximum(0.,delta)/(ALPHA+np.sqrt(deets['variance']))) * margin
    return dict(deets,margin=margin,valid=credible,credit=reward*credible,class_gain=f)


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()

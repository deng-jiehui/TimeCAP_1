"""Give a query a price only after its proposal is committed. No later labels determine the price."""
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
from value_spanindex import (BODY,HEADER,AGE,DELAY,SHIFT,GAP,path as postings,lookup,
        series,retrieve)
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_validity import MAXIMUM,posterior
from value_actionloss import evaluate
from value_releaseunit import share
from value_backcast import delivery,absent
import value_spanindex,value_actionloss,value_trials,value_releaseunit
from value_spantutor import episodes,estimate,exposure,REG,LOWER,EXPOSURE
from value_purchases import weights,value
import value_spantutor,value_purchases

SPACE=HERE/'prices'
FORWARD='signed'
UNBOUND='unsigned'
AXES=(FORWARD,UNBOUND)
MODES=(BODY,HEADER,AGE,DELAY)
DEFAULT=FORWARD


def catalogue(t):
    choices=[];index={};names={}
    for stage,style in product(EFFECTS,MANNER):
        grid=[]
        for c,side in slots(t):
            row=[]
            for group in arrange(t,stage,style,c,side):
                if not group:row.append(-1);continue
                entry=(tuple(sorted(group)),c,SIGNS[side])
                if entry not in index:
                    index[entry]=len(choices)
                    choices.append(dict(terms=entry[0],target=c,sign=entry[2]))
                row.append(index[entry])
            grid.append(row)
        names[stage+'_'+style]=grid
    return choices,names


def spread(t,z,items,mode):
    if len(items)==0:
        return {k:np.zeros((len(z['ix']),0),dtype)for k,dtype in
                (('receipt',int),('rate',float),('age',int))}
    info=series(t,z,ROUND2,mode)
    calls={}
    rows=[]
    for a in items:
        q=tuple(a['terms'])
        if q not in calls:calls[q]=retrieve(z,info,q,mode)
        rows.append(calls[q])
    return {k:np.column_stack([row[k]for row in rows])for k in rows[0]}


def fit(z,y,d,choices,older,direction=True):
    n=len(choices)
    beta=np.zeros(n);scale=np.ones(n);counts=np.zeros(n,int)
    p=z['p'].mean(0)
    for j,q in enumerate(choices):
        cls=q['target']
        beta[j],scale[j],counts[j]=estimate(d['rate'][older,j],d['receipt'][older,j],
                   y[older]==cls,p[older,cls],q['sign']if direction else 0.)
    return beta,scale,counts


def importance(receipts):
    if not receipts.size:return np.zeros_like(receipts,float)
    return np.column_stack([share(a.astype(str),(a>=0)[:,None])[:,0]for a in receipts.T])


def learn(t,choices,d):
    z=prior(t);y=training(t)[z['ix']];p=z['p'].mean(0)
    _,_,ix=episodes(t)
    n=len(ix);m=len(choices)
    receipt=d['receipt'][ix]
    weight=importance(receipt)
    fields=np.array([q['target']for q in choices],int)
    columns=np.arange(m)
    first=np.zeros(n,int)
    output=dict(weight=weight,receipt=receipt,rate=d['rate'][ix],age=d['age'][ix],use=ix,
              prior=p[ix],target=fields,through=first,clock=z['times'][ix],end=z['end'][ix])
    for rule in AXES:
        gains=np.zeros((n,m));impact=gains.copy();moves=gains.copy()
        sign=rule==FORWARD
        for start in range(0,n,CHUNK):
            step=np.arange(start,min(start+CHUNK,n))
            at=ix[step]
            old=np.flatnonzero(z['end']<z['times'][at[0]])
            assert old[-1]<at[0]and z['end'][old].max()<z['times'][at[0]]
            first[step]=z['end'][old].max()
            b,s,_=fit(z,y,d,choices,old,sign)
            x=exposure(d['rate'][at],b,s)
            delta=np.zeros((len(at),m,p.shape[1]))
            delta[:,columns,fields]=x
            moves[step]=x
            gains[step],impact[step]=evaluate(z,at,delta,y)
        assert (first<output['clock']).all()
        assert not np.any(moves[receipt<0])and not np.any(gains[moves==0.])
        beta,scale,count=fit(z,y,d,choices,np.arange(len(y)),sign)
        output.update({rule+'_'+k:v for k,v in dict(beta=beta,scale=scale,count=count,
                       delta=moves,brier=gains,net=impact).items()})
    return output


def spec():
    return dict(code=sha(Path(__file__)),catalog=sha(postings(ROUND2)),feedback=sha(RETURNS),training=sha(STAMP),
        programs=[sha(Path(m.__file__))for m in (value_spantutor,value_actionloss,value_purchases,
                value_releaseunit,value_validity,value_regional)],directions=list(AXES),modes=list(MODES),
        block=CHUNK,max_move=MAXIMUM,seed=SEED,seeds=list(SEEDS),minimum=LOWER)


def receipt():return SPACE/'complete.json'


def build():
    start=monotonic();cfg=spec();f=receipt()
    if f.exists():assert read(f)['spec']==cfg;return
    ledgers={};rows=[]
    for t in TASKS:
        a=SPACE/(t+'.json');b=a.with_suffix('.npz')
        if not a.exists():
            tic=monotonic();choices,aliases=catalogue(t)
            x=spread(t,prior(t),choices,BODY)
            skill=learn(t,choices,x)
            if not b.exists():save_npz(b,**skill)
            else:
                with np.load(b,allow_pickle=False)as old:
                    for k,v in skill.items():np.testing.assert_array_equal(v,old[k])
            publish(a,dict(spec=cfg,book=choices,mapping=aliases,data=sha(b),seconds=monotonic()-tic))
        d=read(a)
        assert d['spec']==cfg and d['data']==sha(b)
        ledgers[t]=sha(a)
        with np.load(b,allow_pickle=False)as raw:q=dict(raw)
        for setting,grid in d['mapping'].items():
            for col,form in enumerate(FORMS):
                ids=np.array([g[col]for g in grid if g[col]>=0],int)
                distinct=np.unique(ids)
                mass=q['weight'].sum(0)
                gains=q[DEFAULT+'_brier']*q['weight']
                net=q[DEFAULT+'_net']*q['weight']
                active=(q[DEFAULT+'_beta']!=0.)&(mass>=LOWER-GAP)
                usable=active&(gains.sum(0)>0.)&(net.sum(0)>=-GAP)
                rows.append(dict(task=t,setting=setting,form=form,intents=len(grid),formed=len(ids),
                    returned=int(np.sum(mass[ids]>0)),enough=int(np.sum(mass[ids]>=LOWER-GAP)),
                    different=len({tuple(d['book'][i]['terms'])for i in ids}),
                    actions=len(distinct),earned=int(usable[distinct].sum())))
        print(utc(),t,len(d['book']),round(monotonic()-start,2),flush=True)
    publish(f,dict(spec=cfg,files=ledgers,summary=table(f.with_suffix('.csv'),rows),seconds=monotonic()-start,utc=utc()))


@lru_cache(7)
def prices(t):
    f=read(receipt());a=SPACE/(t+'.json');b=a.with_suffix('.npz')
    assert f['spec']==spec()and sha(a)==f['files'][t]
    record=read(a);assert sha(b)==record['data']
    with np.load(b,allow_pickle=False)as raw:q=dict(raw)
    mapping={k:np.array(a,int).reshape(-1,len(FORMS))for k,a in record['mapping'].items()}
    return q,record['book'],mapping


if __name__=='__main__':
    ArgumentParser().parse_args();build()

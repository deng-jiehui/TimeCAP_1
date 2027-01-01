"""Frozen exact-language study. Every query is priced before observing new documents."""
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
from value_spanprice import (SPACE,FORWARD,UNBOUND,AXES,MODES,DEFAULT,catalogue,spread,fit,
            importance,receipt as payment,prices)
from value_releaseunit import utility
from value_purchases import EQUALIZATION
from value_offerdesk import best,match
from value_redeem import TRIAL as HISTORICAL
from scipy.special import softmax
import value_spanprice,value_offerdesk,value_redeem

TRIAL='spanpolicy'
MANIFEST=HERE/'orders'
MAIN='evolved'
MANUAL='automatic'
UNLIMITED='combined'
COMMON='common_search'
MIRROR='same_days'
FORCED='no_stop'
TAKE='no_refusal'
NEITHER='neither'
CERT='certified'
HIDDEN='hidden'
RECEIPT='recency'
TITLES='title'
ALT='late'
PAID='paid'
PAST='previous'
EQUAL='equally_eligible'
SEPARATE='pooled'
SLOT='slot'
EXTRA='extra'


def terms_of_trade(z,h,rule=FORWARD):
    w=weights(z['p'].mean(0),h['prior'])
    x=h[rule+'_brier'];f=h[rule+'_net']
    beta=h[rule+'_beta']
    active,cold=utility(x,f,h['weight'],w)
    glob,always=utility(x,f,h['weight'],np.ones_like(w))
    free=(beta!=0.)[None]
    return dict(local=np.sqrt(active*glob)*free,pooled=glob*free,forced=.5*(always+cold),
        approved=np.where(free,.5*(always+cold),-np.inf))


def shrink(z,a,book):
    if not book:return a
    c=np.array([r['target']for r in book])[a];s=np.array([r['sign']for r in book])[a]
    n=len(a);d=np.zeros((n,z['p'].shape[2]));d[np.arange(n),c]=MAXIMUM*s
    extreme=softmax(np.log(z['p'].clip(min=1.e-20))+d[None],axis=-1)
    return np.where((posterior(z,extreme)!=z['pred']).any(0),a,-1)


def fixed_terms(z,h,book,groups):
    row=lambda actor=ACTOR,phase=ROUND2:groups[phase+'_'+actor]
    free=terms_of_trade(z,h)
    scores=free['local'];p=free['pooled'];forced=free['forced']
    a=row();q,role=best(scores,a)
    other=best(scores,row(AUTO))[0]
    # An attempt must be supported by enough different releases. No obligation to trust the answer.
    open_=best(forced,a,True)[0]
    same=best(forced,row(AUTO),True)[0]
    overlap=(q>=0)&(other>=0)
    joint=(q>=0)&(same>=0)
    stat=terms_of_trade(z,h,UNBOUND)
    combined=np.column_stack([row(k)for k in MANNER]+[row(phase=ROUND1)])
    choices={MAIN:q,CERT:shrink(z,q,book),PAST:best(scores,row(phase=ROUND1))[0],
        OPEN:best(scores,row(OPEN))[0],SHAM:best(scores,row(SHAM))[0],MANUAL:other,
        SEPARATE:best(p,a)[0],UNLIMITED:best(scores,combined)[0],
        UNBOUND:best(stat['local'],a)[0],UNBOUND+'_auto':best(stat['local'],row(AUTO))[0],
        MIRROR:np.where(joint,same,-1),PAID:np.where(joint,q,-1),
        COMMON:np.where(overlap,q,-1),EQUAL:np.where(overlap,other,-1),
        FORCED:open_,TAKE:q,NEITHER:open_,RECEIPT:q,TITLES:q,HIDDEN:q,ALT:q}
    for j,kind in enumerate(FORMS):
        choices[kind]=best(scores,a[:,j:j+1])[0]
        choices[AUTO+'_'+kind]=best(scores,row(AUTO)[:,j:j+1])[0]
        for mode in MANNER:
            choices['_'.join((SLOT,mode,kind))]=match(role,row(mode)[:,j])
    assert np.array_equal(choices[MIRROR]>=0,choices[PAID]>=0)
    assert np.array_equal(choices[COMMON]>=0,choices[EQUAL]>=0)
    return choices,role


def read_result(z,actions,h,book,observation,rule=FORWARD,allow=True,silent=False):
    if not book:
        assert (actions<0).all()
        return absent(z)
    v=np.arange(len(actions));ask=actions>=0
    hit=ask&(observation['receipt'][v,actions]>=0)
    beta=h[rule+'_beta'][actions]
    serial=h[rule+'_scale'][actions]
    x=observation['rate'][v,actions]
    coeff=exposure(x,beta,serial)
    if allow:
        positive=(h[rule+'_brier']*h['weight']).sum(0)>0
        net=(h[rule+'_net']*h['weight']).sum(0)>=-GAP
        coeff=np.where((positive&net)[actions],coeff,0.)
    use=hit&(coeff!=0.)&bool(not silent)
    logshift=np.zeros((len(v),z['p'].shape[2]))
    logshift[v,h['target'][actions]]=np.where(use,coeff,0.)
    p=z['p'].copy()
    p[:,use]=softmax(np.log(p[:,use].clip(min=1.e-20))+logshift[None,use],axis=-1)
    def rep(b):return np.broadcast_to(b,z['pred'].shape).copy()
    out=dict(p=p,pred=posterior(z,p),request=rep(actions),asked=rep(ask),observed=rep(hit),
        step=np.abs(p-z['p']).max(-1))
    strict(z,out)
    return out


def parameters(s):
    return dict(code=sha(Path(__file__)),stage=s,price=sha(payment()),baseline=sha(snapshot(HISTORICAL,s)),
        seed=SEED,seeds=list(SEEDS),encoder=sha(Path(value_offerdesk.__file__)),source=sha(Path(value_spanprice.__file__)),
        initial=PRIMARY,ordering=sha(Path(value_trials.__file__)),w=EQUALIZATION)


def suite(t,s):
    h,book,grid=prices(t)
    z=origin(t,s,PRIMARY)
    assert h['end'].max()<z['times'].min()
    actions,role=fixed_terms(z,h,book,grid)
    note=MANIFEST/s/(t+'.json')
    params=parameters(s)
    record=dict(spec=params,intent={a:q.tolist()for a,q in actions.items()},role=role.tolist())
    if note.exists():assert read(note)==record
    else:publish(note,record)
    source_={m:spread(t,z,book,m)for m in MODES}
    d=result(HISTORICAL,t,s)
    out={a:pick(d,a)for a in (PRIOR,PRIMARY,'strict_agent','confirmed')}
    selected={TITLES:HEADER,RECEIPT:AGE,ALT:DELAY}
    for a,q in actions.items():
        mode=selected.get(a,BODY)
        reader=UNBOUND if a in (UNBOUND,UNBOUND+'_auto',TAKE,NEITHER)else FORWARD
        out[a]=read_result(z,q,h,book,source_[mode],reader,a not in (TAKE,NEITHER),a==HIDDEN)
    np.testing.assert_array_equal(out[MAIN]['pred'],out[CERT]['pred'])
    np.testing.assert_array_equal(out[HIDDEN]['p'],z['p'])
    for a in (PAST,OPEN,SHAM,MANUAL,SEPARATE,UNLIMITED,MIRROR,SUBJECT,LANGUAGE):
        same=actions[a]==actions[MAIN]
        np.testing.assert_array_equal(out[a]['p'][:,same],out[MAIN]['p'][:,same])
    evidence=note.with_suffix('.npz')
    arrays={m+'_'+k:q for m,r in source_.items()for k,q in r.items()}
    if evidence.exists():
        with np.load(evidence,allow_pickle=False)as test:
            for m,x in arrays.items():np.testing.assert_array_equal(test[m],x)
    else:save_npz(evidence,**arrays)
    return out


def run(s):
    freeze(TRIAL,s,parameters(s),suite,False)
    flag=MANIFEST/s/'complete.json'
    checks={t:[sha(flag.parent/(t+k))for k in ('.json','.npz')]for t in TASKS}
    ref=dict(spec=parameters(s),records=checks,forecasts=sha(snapshot(TRIAL,s)))
    if flag.exists():assert read(flag)==ref
    else:publish(flag,ref)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)

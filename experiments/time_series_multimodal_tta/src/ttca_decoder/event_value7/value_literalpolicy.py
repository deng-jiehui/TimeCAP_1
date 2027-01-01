"""Pre-query abstention vs a post-reading veto. One literal request per eligible decision."""
from value_literalgain import (OUT,SEED,SEEDS,DAY,Path,TASKS,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,written,AUTO,ALL,VIEWS,BITS,COUNT,marker_,material,METHODS,BOUND,BASE,
       DEPLOY,EPS,moved,role,fast,brier,delivery,strict,freeze,absent,review_calibration,pick,result,
       snapshot,pair_delta,encoding,select,load,reading,run,file,ledger,posterior_credit)
import value_literalread,value_literalgain,value_proceeds

TRIAL='literal'
ACTIVE=('settled',)
RULE='proper'


def bid(d,ledger,methods,rule):
    ok=np.array([v['method']in methods and v['flag']=='search'for v in d['menu']])
    score=ledger['g'].copy()
    if rule=='joint':ok&=ledger['f']>EPS
    if rule=='match':ok&=ledger['fix']>ledger['harm']
    if rule=='sustained':ok&=ledger['repeat']>0
    if rule=='reliable':score/=np.sqrt(ledger['v']+1.)
    # Compare only the columns for this pair; all saw the exact same opportunities in the past.
    return np.where(d['eligible']&ok[None,:],score[None,:],-np.inf)


def plan(prices,reach,mode='free',match=None):
    # Include preapproved counterfactuals that spend the agent's budget even with a negative bid.
    q=prices.argmax(1);score=prices[np.arange(len(q)),q]
    possible=np.isfinite(score)
    use=possible&reach
    if mode=='free':use&=score>EPS
    elif mode=='same':use&=match
    elif mode!='all':raise ValueError(mode)
    return np.where(use,q,-1),possible


def vetoes(bits,credits):
    return np.sum(encoding(bits)*credits,axis=-1)<=EPS


def trade(t,s,name=LABEL,methods=ACTIVE,mode=BASE,rule=RULE,kind='free',match=None,
          veto=True,as_seen=None,override=None,mask=False):
    z,d=load(t,s,name)
    if t not in eligible():return absent(z)
    account=posterior_credit(t,s,name,mode)
    prices=bid(d,account,methods,rule)
    if override is None:idx,possible=plan(prices,d['allowed'],kind,match)
    else:idx,possible=override['request'][0],override['asked'][0]
    r=mode if as_seen is None else as_seen
    i=np.arange(len(idx));j=idx.clip(min=0)
    yes=idx>=0
    block=select(r)
    returned=yes&(d['idx'][block,i,j]>0)
    assert np.all(d['stamp'][block,i,j][returned]<z['times'][returned])
    bits=d['heading'][i,j]if r=='same_title'else d['bits'][block,i,j]
    reject=vetoes(bits,account['words'][j])if veto else np.zeros_like(yes)
    v=np.where(returned&~reject,d['values'][METHODS.index(r),i,j],0.)
    if mask:v=np.zeros_like(v)
    delta=pair_delta(d['first'],d['second'],z['p'].shape[-1],v)
    return delivery(z,idx,possible,returned,delta)


def build(t,s,name=LABEL):
    z,d=load(t,s,name)
    def action(**kw):return trade(t,s,name,**kw)
    a=action()
    out=dict(routine=absent(z),agent=a)
    for key in ALL:
        if key not in ACTIVE:out[key]=action(methods=(key,))
    out['automatic']=action(methods=AUTO)
    out['both']=action(methods=('open','settled'))
    out['combined']=action(methods=(*ACTIVE,*AUTO))
    out['forced']=action(kind='all')
    out['no_veto']=action(veto=False)
    out['always']=action(kind='all',veto=False)
    out['masked']=action(override=a,mask=True)
    for mode in ('same_title','recent','title'):
        out[mode]=action(as_seen=mode,override=a)
    for kind in ('joint','match','reliable'):out[kind]=action(rule=kind)
    for mode in ('actual','raw','presence','intensity','inverted'):out[mode]=action(mode=mode)
    for method in ('open','random','statistical','automatic'):
        out['matched_'+method]=action(methods=AUTO if method=='automatic'else (method,),kind='same',
                                 match=a['request'][0]>=0)
    for v in out.values():strict(z,v)
    return out


def evaluate(s,name=LABEL,title=TRIAL):
    run(name,s)
    cfg=dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),
       sources=sha(reading(name,s)),account=sha(file(name,s)),active=list(ACTIVE),rule=RULE,
       menus=sha(marker_(name)),parents=[sha(Path(m.__file__))for m in
                        (value_literalread,value_literalgain,value_proceeds)])
    freeze(title,s,cfg,lambda t,q:build(t,q,name),False)
    if s=='cal':review_calibration(title)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY)
    evaluate(p.parse_args().stage)

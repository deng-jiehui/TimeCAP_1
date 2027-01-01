"""Predefined restrictions on verified support, using exact prior fallback after a paid reading."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,CACHE)
from value_amendbid import (TRIAL as EDITED, AUDIT, CROSS, ORIGINAL, PRIMARY, PRIOR,
    CLOSE,PHASES,origin,archive,phase,freeze,snapshot,pick,result,review_calibration)
from value_invoice import TRIAL as MATCHED,ROOTPAY
from value_concordance import corpus,CATALOGUE
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN)
from value_exposure import identify,connection
from value_samecopy import social,sanitize
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
from datetime import datetime,timezone
from itertools import chain
import value_amendbid,value_exposure,value_samecopy,value_invoice,value_concordance,value_topicviews
import re
from value_bearing import (STORE,USED,OLD,CONTROL,NEW,NEW_FULL,SHARED,source,manifest,load,response,
        answers,quote,params,clock,unpack,ORDERS,OPTIONS)
from value_trials import strict
import value_bearing

TRIAL='bearingcheck'
RECORD=STORE/'applied'
LABEL={OLD:'root',CONTROL:'conditional',NEW:'paired',NEW_FULL:'free'}
UNSEEN='mask'
WHOLE='full'
DIRECT='direct'
TOPICAL='relevant'
VOTE='general'
OTHER='rejected'
RESTRICTIONS=(WHOLE,DIRECT,TOPICAL,VOTE,OTHER,UNSEEN)


def support(p):
    if p is None:return False,False,False,'unverified'
    n=np.asarray(p)
    assert n.shape==(3,3)
    cols=n.argmax(-1)
    unique=(n==n.max(1,keepdims=True)).sum(1)==1
    x=(cols==0)&unique
    y=(cols<2)&unique
    correct=bool(x.all())
    broad=bool(y.all())
    general=int(y.sum())>=2
    if not np.all(unique):label='tie'
    elif correct:label='direct'
    elif (cols==1).all():label='related'
    elif (cols==2).all():label='unrelated'
    elif broad:label='topic_agreed'
    else:label='disagreement'
    return correct,broad,general,label


def changed(item,prior,mask):
    assert len(mask)==item['pred'].shape[1]
    adhere=np.broadcast_to(mask,item['pred'].shape)
    p=np.where(adhere[:,:,None],item['p'],prior['p'])
    cls=np.where(adhere,item['pred'],prior['pred'])
    return item|dict(p=p,pred=cls,step=np.where(adhere,item['step'],0.))


def record(t,s):
    p,item,fees=source(t,s);u=load(s);scores=answers(s)
    prior=item[PRIMARY];z=origin(t,s,PRIMARY)
    out={k:item[k]for k in (PRIOR,PRIMARY)};report=[];assign=[]
    for node in USED:
        r=item[node];name=LABEL[node];keys=u['orders'][t][node]
        verdicts=[support(scores.get(k))for k in keys]
        seen=r['observed'][0];ask=r['asked'][0]
        direct,topic,general=np.asarray([m[:3]for m in verdicts],bool).T
        assert not (direct&~topic).any()and not (topic&~general).any()and not(general&~seen).any()
        mixed=np.asarray([m[3]for m in verdicts])
        for i in np.flatnonzero(ask):
            key=keys[i];b=u['record'].get(key,{})
            assign.append(dict(task=t,tag=name,position=int(i),day=str(p['dates'][i]),id=str(p['ids'][i]),
              request=int(r['request'][0,i]),units=int(fees[node][i]),status=mixed[i]if key else 'miss',
              word_key=digest(b.get('words',[])),receipt=b.get('receipt',''),
              release=b.get('issued',0),connection=b.get('service',''),identifier=key,
              already_updated=bool(np.any(prior['p'][:,i]!=out[PRIOR]['p'][:,i])),
              delta=bool(np.any(r['step'][:,i])),class_changed=bool(np.any(r['pred'][:,i]!=prior['pred'][:,i]))))
        for mode,keep in zip(RESTRICTIONS,(seen,direct,topic,general,seen&~topic,np.zeros_like(seen)),strict=True):
            arm=name+'_'+mode
            y=changed(r,prior,keep)
            strict(z,y)
            if mode==WHOLE:
                for v in ('p','pred','request','step'):np.testing.assert_array_equal(y[v],r[v])
            elif mode==UNSEEN:
                for v in ('p','pred'):np.testing.assert_array_equal(y[v],prior[v])
            out[arm]=y
            adopted=y['step'].max(0)>0
            assert np.all(keep|~adopted)
            counts=Counter(mixed[seen].tolist())
            report.append(dict(task=t,method=arm,n=len(ask),asked=int(ask.sum()),
                 miss=int((ask&~seen).sum()),returned=int(seen.sum()),fee=int(fees[node].sum()),
                 eligible=int(keep.sum()),read_and_unchanged=int((seen&~adopted).sum()),
                 updated=int(adopted.sum()),flipped=int((y['pred']!=prior['pred']).any(0).sum()),
                 **{k:int(counts[k])for k in ('direct','related','topic_agreed','unrelated',
                     'disagreement','tie','unverified')}))
    f=RECORD/s/(t+'.json')
    info=dict(spec=settings(s),counts=report,receipts=assign)
    if f.exists():assert read(f)==info
    else:publish(f,info)
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),judge=sha(Path(value_bearing.__file__)),data=sha(manifest(s)),
         votes=sha(response(s)),seed=SEED,seeds=list(SEEDS),stage=s,gates=list(RESTRICTIONS),
         note='after-reading agreement only. Query charges, index and priors unchanged.')


def run(s):
    freeze(TRIAL,s,settings(s),record,False)
    f=RECORD/s/'complete.json'
    if not f.exists():
        docs={t:read(f.parent/(t+'.json'))for t in TASKS}
        files={k:table(f.parent/(k+'.csv'),[r for d in docs.values() for r in d[k]])for k in ('counts','receipts')}
        publish(f,dict(spec=settings(s),tables=files,predictions=sha(snapshot(TRIAL,s))))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)

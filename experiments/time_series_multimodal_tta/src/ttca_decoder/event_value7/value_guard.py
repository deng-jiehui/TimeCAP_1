"""Test explicit query-to-source matching with the same responses. No hidden fallback to a different instrument."""
from value_permit import (TASKS,PHASES,Path,read,digest,sha,np,Counter,ArgumentParser,monotonic,utc,SEED,
       ROOT,state,current,payload,plan,select,source,MODES,ATTR,rank,absent,mark,result,pick,strict,
       review_calibration,freeze,NAME as PRIOR,CHANGES,PAST)
from value_fitcheck import coverage,results,path
from value_manual import compare
import value_permit,value_fitcheck

NAME='guard'


def permitted(t,s,mode,rule='strong',standard='yes',link=False,mask=frozenset()):
    p=plan(t,s,mode,rule,mask)
    score=results(s)[t]['links']
    j=p['action']
    if mode in ATTR:
        assert not mask
        np.testing.assert_array_equal(j,compare(t,s)[mode]['index'])
        pair=np.array([f[standard]for f in coverage(t,s,mode)])
    else:pair=j>=0
    if link:
        pair&=np.array([score[k]['yes'] if k>=0 else False for k in j])
    return dict(p,ask=p['ask']&pair)


def auto(t,s,rule='strong',factor='yes',semantic=True):
    p=plan(t,s,'automatic',rule)
    connection=results(s)[t]['links']
    weight=np.array([connection[j][factor]if j in connection else 0. for j in range(len(p['direction']))])
    score=weight*p['direction'].sum(1)
    x=np.maximum(0.,compare(t,s)['target']['score'])
    if semantic:score=score*x
    else:score=np.broadcast_to(score,x.shape)
    return dict(p,action=score.argmax(1),ask=score.max(1)>0.)


def suite(t,s):
    z=state(t,s);r=payload(t,s)
    previously=result(PRIOR,t,s)
    out={k:pick(previously,k)for k in ('routine','lesson','automatic','economic','catalogue','open','scrambled')}
    p=permitted(t,s,'lesson')
    for k in ATTR:out['check_'+k]=select(z,r,permitted(t,s,k))
    out['strict']=select(z,r,permitted(t,s,'lesson',standard='strict'))
    out['relevance']=select(z,r,permitted(t,s,'lesson',link=True))
    out['no_keep']=select(z,r,p,post=False)
    out['masked']=select(z,r,p,hide=True)
    for method in ('automatic','economic','target','history','open','catalogue','scrambled'):
        out[method+'_match']=select(z,r,plan(t,s,method),force=p['ask'])
    for op in ('yes','p','strict'):
        q=auto(t,s,factor=op)
        out['linked_'+op]=select(z,r,q)
        out['linked_'+op+'_match']=select(z,r,q,force=p['ask'])
    for rule in MODES[1:]:
        out['check_'+rule]=select(z,r,permitted(t,s,'lesson',rule))
        out['linked_'+rule]=select(z,r,auto(t,s,rule))
    for k,item in out.items():strict(z,item)
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    a=p.parse_args()
    s=a.stage
    cfg=dict(previous=sha(mark(PRIOR,s)),iteration=source(s),decisions=sha(path(s)),seed=SEED,
           programs=[sha(Path(v.__file__))for v in (value_permit,value_fitcheck)]+[sha(Path(__file__))])
    freeze(NAME,s,cfg,suite,restrict=False)
    if s=='cal':review_calibration(NAME)

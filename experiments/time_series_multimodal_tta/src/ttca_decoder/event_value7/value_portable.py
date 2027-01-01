"""Does cross-environment replication improve the chosen question at the original one-report budget?"""
from value_transfer import (SEED,SEEDS,TASKS,AREA,OUT,read,publish,table,monotonic,utc,lru_cache,digest,
         Counter,Path,sha,ArgumentParser,np,training,VERSION,effects,stamp)
from value_anchor import (prepare,choice,act,strict,match,publication,absent,freeze,review_calibration,
                          DEPLOY,phases,condition,posterior)
from value_contracts import EPS,choose
from value_trials import mark,result,pick
from functools import partial
import value_contracts,value_nooffer

TRIAL='portable'
RULES=('agent','auto','joint','trained','script','former','prior','open','novice','new','free')
FOCUS=('agent','auto','joint','new','script')


def records(t,s,style):
    z,a,defs,d,m=effects(t,s)
    v=m[style]
    ok=(np.abs(v)>EPS).any(-1)
    return z,a,defs,dict(access=d['access'],one=v,one_ok=ok)


def process(t,s,style,version='one'):
    return prepare(t,s,version,loader=partial(records,style=style))


def read_as(primary,other,col,ask):
    # A different decoder at the original decision time, without training or re-selecting a question.
    mask=publication(primary,col,ask)[1]
    np.testing.assert_array_equal(primary['a']['doc'],other['a']['doc'])
    out=act(other,col,ask)
    np.testing.assert_array_equal(out['request']>=0,np.broadcast_to(mask,out['request'].shape))
    return out


def suite(t,s):
    ctx=process(t,s,'common')
    out={'routine':absent(ctx['z'])}
    for name in RULES:
        col,ask=choice(ctx,name)
        out[name]=act(ctx,col,ask)
        if name in FOCUS:
            for tag in ('auto','prior','target','history','public'):
                other=choice(ctx,tag)[0]
                out[name+'_at_'+tag]=act(ctx,other,match(ctx,col,ask,other))
            for mode in ('previous','paired','at_issue','no_decline','ignore'):
                out[name+'_'+mode]=act(ctx,col,ask,mode)
            out[name+'_always']=act(ctx,col,col>=0)
    for v in VERSION:
        if v=='common':continue
        alt=process(t,s,v)
        for k in FOCUS:
            out[v+'_'+k]=act(alt,*choice(alt,k))
            out['held_'+v+'_'+k]=read_as(ctx,alt,*choice(ctx,k))
    for v in ('consistent','flat','permuted','proper','literal'):
        alt=process(t,s,'common',v)
        for k in FOCUS:
            out[v+'_'+k]=act(alt,*choice(alt,k))
            if k in ('agent','new','joint'):
                col,ask=choice(alt,k)
                auto=choice(alt,'auto')[0]
                out[v+'_'+k+'_auto']=act(alt,auto,match(alt,col,ask,auto))
    return out


def config(s):
    return dict(program=sha(Path(__file__)),reader=[sha(stamp(q))for q in (*phases(s),s)],
         prior=[sha(Path(m.__file__))for m in (value_contracts,value_nooffer)],seed=SEED,variants=list(VERSION))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)

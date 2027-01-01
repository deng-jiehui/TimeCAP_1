"""Ask only if plausible answers could change the decision. Commit all branches before seeing a report."""
from value_belief import (np,Path,sha,settings,SEED,SEEDS,SPLIT,SUPPORT,SIZES,EPS,ArgumentParser,
        DEFAULT,SOURCES,DEPLOY,phases,names,posterior,priors,strict,absent,freeze,review_calibration,
        publication,develop,value_credit,value_shared,value_native,value_repeatable)
import value_belief,value_news

TRIAL='wager'
VARIANTS=('empirical','calibrated','prior','soft','useful','proper','hard','literal','flat','shuffle','raw')
PRINCIPALS=('agent','auto','joint')


def decide(ctx,key):
    if ctx['source']=='native':col,ask=value_native.ask(ctx,key)
    else:col,ask=value_repeatable.route(ctx,key)
    ids=np.arange(len(ask))
    return col,ask&(ctx['score'][ids,col]>EPS)


def settle(ctx,col,ask,control='issued'):
    z=ctx['z'];i=np.arange(len(col))
    tried,issued,seen,ok=publication(ctx,col,ask)
    code=ctx['code'][i,col]
    ok=ok&(code>=0)
    if control in ('paired','past'):
        old=priors(z)
        ok=ok&(old>=0)&ok[old]
        if control=='past':code=code[old]
    if control=='ignore':ok[:]=False
    rate=ctx['rate'][i,col]*ok
    branch=ctx['table'][:,i,col,np.maximum(0,code)]
    p=np.where(rate[None,:,None]>0.,branch,z['p'])
    align=lambda x:np.broadcast_to(x,z['pred'].shape).copy()
    out=dict(p=p,pred=posterior(z,p),asked=align(tried),observed=align(seen),
              request=align(np.where(issued,col,-1)),step=align(rate)*np.any(p!=z['p'],axis=-1))
    strict(z,out)
    return out


def suite(main,title,make,variants=VARIANTS):
    out={'routine':absent(main['z'])}
    for key in PRINCIPALS:
        col,ask=decide(main,key)
        out[key]=settle(main,col,ask)
        out[key+'_all']=settle(main,col,ask|True)
        out[key+'_header']=settle(title,col,ask)
        out['title_'+key]=settle(title,*decide(title,key))
        for method in ('ignore','paired','past'):out[key+'_'+method]=settle(main,col,ask,method)
        for tag in ('auto','target','history','public'):
            j=decide(main,tag)[0]
            paid=value_news.same_cost(main,col,ask,j)
            out[key+'_clock_'+tag]=settle(main,j,paid)
    for option in variants:
        ctx=make(option)
        for key in PRINCIPALS:out[option+'_'+key]=settle(ctx,*decide(ctx,key))
    return out


def trial(t,stage):
    results={}
    for source in SOURCES:
        one=lambda variant:develop(t,stage,source,variant)
        for arm,item in suite(one('change'),one('header'),one).items():
            if arm=='routine':
                if arm in results:np.testing.assert_array_equal(results[arm]['p'],item['p'])
                results[arm]=item
            else:results[source+'_'+arm]=item
    return results


def config(stage):
    return dict(name=TRIAL,seed=SEED,seeds=list(SEEDS),powers=SIZES.tolist(),support=SUPPORT,
            split=SPLIT,variants=list(VARIANTS),native=settings(stage),field=value_credit.recipe(stage),
            word=[sha(value_shared.stamp(s))for s in (*phases(stage),stage)],
            code=[sha(Path(m.__file__))for m in (value_belief,value_news)],program=sha(Path(__file__)))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=DEPLOY)
    stage=parser.parse_args().stage
    freeze(TRIAL,stage,config(stage),trial,restrict=False)
    if stage=='cal':review_calibration(TRIAL)

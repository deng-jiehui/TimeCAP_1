"""Does learning what to look for help beyond the query implementation and legal title information?"""
from value_credit import (np,Path,sha,TASKS,SEEDS,SEED,OUT,freeze,review_calibration,STAGES,ArgumentParser,
        context,posterior,strict,absent,publication,apply,DEFAULT,recipe,EPS,POST,priors,read,phases,
        TRIAL as PARENT,names,post)
from value_textpool import OPEN,STYLES,MATCHES,offers
from value_debate import FROZEN,TRAINED
from value_trials import mark,result,pick
from value_lens import MARGINAL
from value_data import utc
import value_lens,value_shared,value_credit,value_debate

SOURCE=dict(news=value_lens,press=value_shared)
AUTO=(*FROZEN,'history','public','target')
AGENT=(*TRAINED,*OPEN,'initial','different')
POOL=dict(auto=AUTO,agent=AGENT,static=('history','public','target'),open=OPEN,
       joint=(*AUTO,*AGENT),subjects=TRAINED,novice=('base','doubt','initial','different'),
       informed=('lessons','repaired','opposite','defend'),guided=('feedback','ordinary','headline'))
POOLS=('agent','auto','joint','subjects','open','informed','static','novice','guided')
VARIANTS=('before','forced','reported')
TERMS=('context','blind','none','index','vector','contrast','permuted')


def pool(ctx,key):
    allowed=POOL.get(key,(key,))
    return np.array([j for j,d in enumerate(ctx['defs'])if d['mode']in allowed],int)


def choose(ctx,key):
    cand=pool(ctx,key)
    assert len(cand)
    w=ctx['score'][:,cand]
    best=w.argmax(1)
    return cand[best],w.max(1)>0.


def rename(ctx,col,key):
    vals=names(ctx['defs'])
    indices=[]
    for j in col:
        d=ctx['defs'][j]
        if d['goal']<0:tag='target'if key in FROZEN else 'doubt'
        else:tag=key+'_'+str(d['goal'])
        indices.append(vals.index(tag))
    return np.array(indices)


def same_cost(ctx,col,ask,candidate):
    # Only the paid clocks are copied. The response, acceptance and effect are recomputed independently.
    paid=publication(ctx,col,ask)[1]
    actual=publication(ctx,candidate,paid)[1]
    assert (actual==paid).all()
    return paid


def combined(ctx,out):
    for key in (*POOLS,*STYLES,*MATCHES,*OPEN):
        col,ask=choose(ctx,key)
        out[key]=apply(ctx,col,ask)
        out[key+'_always']=apply(ctx,col,ask|True)
        if key not in POOLS:continue
        for way in VARIANTS:out[key+'_'+way]=apply(ctx,col,ask,way)
    for key in ('agent','joint','auto','subjects','open'):
        col,ask=choose(ctx,key)
        for control in ('blank','pair','lag'):
            out[key+'_'+control]=apply(ctx,col,ask,control=control)
        for other in ('auto','static','target','history','public'):
            candidate=choose(ctx,other)[0]
            paid=same_cost(ctx,col,ask,candidate)
            out[key+'_clock_'+other]=apply(ctx,candidate,paid)
        for method in STYLES:
            candidate=rename(ctx,col,method)
            used=publication(ctx,col,ask)[1]
            if method in FROZEN:used=same_cost(ctx,col,ask,candidate)
            out[key+'_words_'+method]=apply(ctx,candidate,used)
    return out


def test(t,stage,source):
    def session(**kwargs):
        return context(t,stage,loader=source.scores,**kwargs)
    ctx=session()
    out=combined(ctx,{'routine':absent(ctx['z'])})
    # A deployable title-only controller sees no text embedding from the body in training or inference;
    # the underlying search engine still uses its shared article index.
    for key in (*TERMS[1:],'log','uniform','absolute','extra','proper','hard','literal','flat','shuffle'):
        run=session(mode=key if key in TERMS else 'context',method=key if key in ('log','uniform')else 'raw',
                    rule=key if key in ('hard','literal','proper')else DEFAULT,flat=key=='flat',
                    shuffled=key=='shuffle',discount=1. if key=='extra'else 0. if key=='absolute'else .5)
        for which in ('agent','auto','joint','subjects','open'):
            out[key+'_'+which]=apply(run,*choose(run,which))
        if key=='blind':
            for which in ('agent','auto','joint','subjects','open'):
                col,ask=choose(ctx,which)
                out['same_title_'+which]=apply(run,col,ask)
    return out


def run(stage,kind):
    m=SOURCE[kind]
    spec=dict(stage=stage,seed=SEED,seeds=list(SEEDS),inputs=[sha(m.stamp(s))for s in (*phases(stage),stage)],
             writer=sha(value_debate.DONE),program=sha(Path(__file__)),version=sha(Path(m.__file__)),
             parent=sha(Path(value_credit.__file__)),kind=kind)
    freeze(kind,stage,spec,lambda t,s:test(t,s,m),restrict=False)
    if stage=='cal':review_calibration(kind)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    p.add_argument('kind',choices=list(SOURCE))
    a=p.parse_args()
    run(a.stage,a.kind)

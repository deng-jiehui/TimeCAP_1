"""Give every question the same previously vetted nonlinear reader, including no-search and title controls."""
from value_conditional import (TASKS,SEEDS,SEED,Path,read,sha,stamp,retrieved,DEFAULT,unique,np,
           value_incontext,ArgumentParser,lru_cache)
from value_unite import joint
from value_repeatable import (prepare,revise_one,posterior,absent,strict,phases,same_cost,freeze,review_calibration,
           value_credit)
from value_native import ask,translate,DEPLOY,settings
from value_belief import develop
from value_wagers import suite as wagering,config as signed
import value_conditional,value_repeatable,value_wagers

TRIAL='nonlinear'
LEVELS=('gross','single','no_clock','proper','uniform','log','soft','flat','shuffle')
POLICIES=('agent','auto','joint','editor','catalog','naive','explore','focus','words','script','prepared')
ROUTING=('agent','auto','joint')
PLAN=('calibrated','literal','proper','empirical','shuffle')


@lru_cache(1)
def available():
    prior=value_incontext.stamp('fit')
    assert read(prior)['spec']==value_incontext.spec('fit')
    return set(read(prior)['eligible'])


def deindex(matrix,pos,ok):
    assert (pos[ok]>=0).all()
    value=np.where(ok[None,:,:,None],matrix[:,pos],0.).mean(0)
    np.testing.assert_allclose(value.sum(-1),ok,atol=1.e-7)
    return value


@lru_cache(16)
def load(t,stage):
    z,a,defs=joint(t,stage)
    index=unique(t,stage)
    pos=index['access']
    first,second=(retrieved(t,stage,name)for name in DEFAULT)
    np.testing.assert_array_equal(first['eligible'],second['eligible'])
    np.testing.assert_array_equal(first['ix'],second['ix'])
    valid=(pos>=0)&first['eligible'][pos]&(t in available())
    assert not np.any((a['doc']=='')!=(pos<0))
    groups=np.where(pos>=0,index['group'][pos],'')
    v=dict(context=deindex(second['p'],pos,valid),blind=deindex(first['p'],pos,valid),eligible=valid)
    return z,dict(a,actual=groups),defs,v


def signal(t,s,source):
    z,a,defs,v=load(t,s)
    p=z['p'].mean(0)[:,None]
    return z,a,defs,dict(default=v['context']-v['blind'],raw=v['context']-p,header=v['blind']-p),v['eligible']


def precheck(z,other,alpha):
    p=z['p']+alpha*(other-z['p'])
    if alpha==1.:p=other.copy()
    return dict(absent(z),p=p,pred=posterior(z,p))


def create(t,stage,loader=load):
    """previous calibration and support define all weights. No feedback from the cases under study."""
    z=loader(t,stage)[0]
    eligible=t in available()
    other=value_incontext.readout(t,stage)if eligible else z['p']
    out={'routine':absent(z),'state':precheck(z,other,1.),'blend':precheck(z,other,.25)}
    one=lambda v:prepare(t,stage,'word',v,loader=loader)
    main=one('evidence')
    title=one('blind')
    for key in POLICIES:
        j,search=ask(main,key)
        out[key]=revise_one(main,j,search)
        if key not in ROUTING:continue
        out[key+'_all']=revise_one(main,j,search|True)
        out[key+'_title']=revise_one(title,j,search)
        out['title_'+key]=revise_one(title,*ask(title,key))
        for mode in ('pre','masked','always','paired','previous','keep'):
            out[key+'_'+mode]=revise_one(main,j,search,mode)
        for alt in ('naive','auto','target','history','public'):
            col=ask(main,alt)[0]
            count=same_cost(main,j,search,col)
            out[key+'_at_'+alt]=revise_one(main,col,count)
        for i,mode in enumerate(('headline','common','feedback','base','advice','repair')):
            col=translate(main,j,i)
            paid=value_credit.publication(main,j,search)[1]
            if i<3:same_cost(main,j,search,col)
            out[key+'_topic_'+mode]=revise_one(main,col,paid)
    for variant in LEVELS:
        v=one(variant)
        for key in ROUTING:out[variant+'_'+key]=revise_one(v,*ask(v,key))
    if not eligible:
        # Negative control. Never spend a request using this reader.
        out={key:absent(z) for key in out}
    return out


def suite(t,stage):
    result=create(t,stage)
    one=lambda variant:develop(t,stage,'native',variant,signal)
    committed=wagering(one('change'),one('header'),one,PLAN)
    for key,d in committed.items():
        if key=='routine':continue
        result['commit_'+key]=d if t in available()else absent(one_z(t,stage))
    return result


def one_z(t,stage):return load(t,stage)[0]


def config(stage):
    stages=(*phases(stage),stage)
    return dict(code=sha(Path(__file__)),reader=sha(Path(value_conditional.__file__)),
             pretest=[sha(value_incontext.stamp(s))for s in stages],
             inputs=[sha(stamp(s,k))for s in stages for k in DEFAULT],
             variants=list(LEVELS),threshold='prior diagnostic',policy=signed(stage),
             repeat=sha(Path(value_repeatable.__file__)))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    a=p.parse_args()
    freeze(TRIAL,a.stage,config(a.stage),suite,restrict=False)
    if a.stage=='cal':review_calibration(TRIAL)

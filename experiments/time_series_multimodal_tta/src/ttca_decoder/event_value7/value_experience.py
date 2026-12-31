"""Paired one-request interventions on the dated catalogue. Decisions precede any returned text."""
from value_data import (TASKS,SEEDS,np,sha,read,Path,OUT,utc,monotonic,publish,table,
                         lru_cache,ArgumentParser,training,digest)
from value_panel import TITLE,TEXT,posterior,PROMPTS
from value_views import BASE,mark,unified,post
from value_actions import execute,DIR
from value_trials import freeze,absent,review_calibration
from value_contrast import condition,center
from value_agent import ask
from value_reflect import notes_file
from value_memory import lookup
from value_calibration import forecast
import value_trials as trials
import value_views as views
import value_actions as logic

STAGES={'standard':(),'fresh':('joint',),'reflect':('joint','experience')}


def requests(z,arms,stage,test):
    def full(name):
        return np.full_like(z['pred'],arms.index(name))
    choices={k:full(k) for k in (*PROMPTS,'public')}
    assert list(arms[:4])==list(PROMPTS)
    if test!='standard':
        vals=np.asarray([arms.index('joint_'+str(s))for s in SEEDS])[:,None]
        choices['trained']=np.broadcast_to(vals,z['pred'].shape)
        choices['rerank']=ask(z,stage,key='forced')
        choices['rerank_skip']=ask(z,stage)
    if test=='reflect':
        for k in ('history_automatic','history_free','randomize_automatic','randomize_free'):
            choices[k]=full('experience_'+k)
    return choices


def held(z,desired,schedule):
    """No transfer of returned information. Invalid queries cannot be sent or replaced."""
    a=np.where(schedule,desired,-1)
    return np.where(z['wording'][np.arange(a.shape[1]),a.clip(min=0)]!='',a,-1)


@lru_cache(None)
def experience(stage):
    p=read(notes_file(stage))
    assert p['digest']==digest([p['policies'],p['cases']])
    return p['cases']


def affordable(z,stage,mode):
    price=np.array([experience(stage)[u][mode]['economic']for u in z['ids']])
    return np.broadcast_to(price>0,z['pred'].shape)


def header(z,idx):
    """A deployable title comparator with its own article history. No full-text score or embedding."""
    n=idx.shape[1]
    row=np.arange(n)
    current=idx.clip(min=0)
    issued=held(z,idx,idx>=0)
    observed=(issued>=0)&(z['doc'][row,current]!='')
    y=z[TITLE][row,current,:-1]
    scale=y.sum(-1)
    text=center(np.log(y+1.e-12))
    text=np.where(observed[...,None],text,0.)
    distinct=np.searchsorted(z['times'],z['times'],side='left')
    num=np.pad(np.cumsum(text,1),((0,0),(1,0),(0,0)))[:,distinct]
    den=np.pad(np.cumsum(observed,1),((0,0),(1,0)))[:,distinct,None]
    avg=num/np.maximum(den,1)
    gain=np.where(observed&(scale>1.e-12),.5,0.)
    q=condition(z['p'],.875*avg+.125*text,gain)
    return dict(p=q,pred=posterior(z,q),asked=idx>=0,request=issued,observed=observed,step=gain)

def price(z,idx,after,model):
    # No calibration when declining. A separately evaluated calibrated prior can be a stronger control.
    return execute(z,idx,after,guard=model=='guard',fraction=1. if model=='now'else .125)


def compare(z,req,test,stage,after):
    result=dict(fixed=absent(z))
    if test=='reflect':
        plan=affordable(z,stage,'history')
        raw=req['history_free']
        chosen=np.where(plan,raw,-1)
        r=execute(z,chosen,after)
        result.update(agent=r,no_skip=execute(z,raw,after),no_keep=execute(z,chosen,after,guard=False),
                    neither=execute(z,raw,after,guard=False),
                    distorted=execute(z,np.where(affordable(z,stage,'randomize'),req['randomize_free'],-1),after),
                    past=execute(z,chosen,after,past=True,align=r),
                    stale=execute(z,chosen,after,substitute=True,align=r),
                    same_no_body=execute(z,chosen,after,mode=TITLE),own_header=header(z,chosen))
        active=r['request']>=0
        for k,v in req.items():
            if k=='rerank_skip':continue
            out=execute(z,np.where(active,v,-1),after)
            if k in (*PROMPTS,'public','history_automatic','randomize_automatic'):
                assert (out['request']>=0).sum()==active.sum()
            result[k+'_matched']=out
        np.testing.assert_array_equal(result['same_no_body']['p'],z['p'])
    for name,r in req.items():
        # Keep the always-available interventions once using references to the stored predictions.
        if test!='standard' and name in (*PROMPTS,'public'):
            continue
        if test=='reflect' and name in ('trained','rerank','rerank_skip'):continue
        for kind in ('guard','all','now'):result[name+'_'+kind]=price(z,r,after,kind)
    return result


def collect(t,stage,test):
    z,arms=unified(t,stage,STAGES[test])
    req=requests(z,arms,stage,test)
    return compare(z,req,test,stage,post(z,stage))


def spec(stage,test):
    return dict(code=sha(Path(__file__)),control=sha(DIR/stage/'complete.json'),
       reader=sha(Path(views.__file__)),operator=sha(Path(logic.__file__)),
       matrices={p:sha(mark(stage,p)) for p in (BASE,*STAGES[test])},
       trained=sha(trials.mark('joint',stage)) if test!='standard'else None,
       experience=sha(notes_file(stage)) if test=='reflect'else None)


def run(stage,test):
    label='dated_'+test
    freeze(label,stage,spec(stage,test),lambda t,s:collect(t,s,test))
    if stage=='cal':review_calibration(label)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('test',choices=STAGES)
    arg=p.parse_args()
    run(arg.stage,arg.test)

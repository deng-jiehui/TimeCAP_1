"""Learn one query, decline to search or keep the current answer. Frozen action-level controls."""
from value_foilworth import (ROOT,VAULT,DAY,SEED,SEEDS,TASKS,SPEC,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,OUT,lru_cache,query,signature,section,clean,SOURCES,
       state,previous,catalogue,archive,BOOK,CONTRACT,frequency,np,fixed,limit,history,data,vectors,
       rows,paragraph,CHECK,FLEET,GENERIC,PROMPTS,VERSIONS,options,SIDES,SELECT,SINGLE,SPLIT,AUTO,
       save_npz,current,MODES,stamp,load,vector,training,stats,posterior,vote,role,reach,brier,moved,BOUND,
       STAGES,DIRECTIONS,RULES,MIN,EPS,periods,index,column,fast,credit,values,learn,price,file)
from value_trials import freeze,review_calibration,strict,absent,pick,mark,result
from value_backcast import delivery
import value_foilworth,value_backcast,value_foilread

TRIAL='foils'
GROUPS=dict(agent=('trained',),bare=('bare',),reversed=('reversed',),
      literal=('literal',),statistical=('statistical',),definition=('definition',),dictionary=('dictionary',),
      auto=('literal','statistical','definition','dictionary'),
      together=('trained','bare'),all=tuple(k for k in FLEET if k!='reversed'))
DEFAULT='center'
MAIN='contrast'
MODE='joint'
CONTROL=('literal','statistical','definition','dictionary','bare','reversed')


def quotes(d,paid,versions,rules,methods,rule):
    assert all(v['layout']==digest(d['layout'])for v in paid)
    for i,r in enumerate(d['layout']):
        if r['version'] not in versions or not r['valid']:continue
        for name in rules:
            for m in methods:
                v=[a['log'][name+'/'+m][i]for a in paid if a['eligible']]
                fee=learn(v)
                yield dict(j=i,find=name,read=m,price=price(fee,rule),v=fee,topic=r['group'],
                      version=r['version'],choice=r['choice'])


def highest(items):
    return max(items,key=lambda r:(r['price'],r['v']['g'],r['v']['f']),default=None)


@lru_cache(2000)
def choose(t,s,owner,rule,methods,selector):
    z,d=load(t,s)
    return highest(quotes(d,values(s)[t],GROUPS[owner],rule,methods,selector))


def choose_again(d,decision,version):
    if decision is None:return None
    for j,r in enumerate(d['layout']):
        if r['choice']==decision['choice']and r['version']==version:
            return dict(decision,j=j,version=version)
    return None


def apply(z,d,decision,scene='planned',match=None):
    if decision is None:return absent(z)
    j=decision['j']
    if not d['layout'][j]['valid']:return absent(z)
    active=reach(z)if scene!='wide'else np.ones(len(z['ix']),bool)
    if scene in ('mandatory','both'):schedule=active
    else:schedule=active&(decision['price']>0.)
    if match is not None:schedule=match
    rule=index(z,d,decision['find'],j)
    ids,delta=vector(z,d,j,rule,decision['read'])
    hit=schedule&(ids>=0)
    sign=role(z,delta)
    use=hit
    if scene not in ('commit','both'):
        signs=decision['v']['body']
        use=hit&np.where(sign<0,signs[0],signs[1])&(sign!=0)
    if scene=='hidden':use=np.zeros_like(use)
    return delivery(z,np.where(schedule,j,-1),np.ones_like(active),hit,np.where(use[:,None],delta,0.))


def suite(t,s):
    z,d=load(t,s)
    def plan(owner='agent',rule=(DEFAULT,),methods=(MAIN,),selector=MODE):
        return choose(t,s,owner,rule,methods,selector)
    def act(*args,**kw):return apply(z,d,plan(*args,**kw))
    master=plan()
    out=dict(routine=absent(z),agent=apply(z,d,master))
    issued=out['agent']['request'][0]>=0
    for name in ('mandatory','commit','both','wide','hidden'):
        out[name]=apply(z,d,master,scene=name)
    for group in GROUPS:
        if group!='agent':out[group]=act(group)
        out[group+'_proper']=act(group,selector='proper')
        if group in CONTROL:
            other=choose_again(d,master,group)
            out[group+'_same']=apply(z,d,other,match=issued)
    for retrieval in RULES:
        out['agent_'+retrieval]=act(rule=(retrieval,))
        out['auto_'+retrieval]=act('auto',rule=(retrieval,))
        if master is not None:trial=dict(master,find=retrieval)
        else:trial=None
        out[retrieval+'_same']=apply(z,d,trial,match=issued)
    for name in MODES[1:]:
        out[name]=act(methods=(name,))
        out[name+'_same']=apply(z,d,dict(master,read=name)if master else None,match=issued)
    for selector in ('consensus','conservative','class'):
        out[selector]=act(selector=selector)
    for group in ('agent','auto','together'):
        out[group+'_choose']=act(group,RULES)
    return out


def settings(s):
    return dict(history=sha(file(s)),forecasts=sha(stamp(s)),seed=SEED,seeds=list(SEEDS),stage=s,
        methods={k:list(v)for k,v in GROUPS.items()},main=[DEFAULT,MAIN,MODE],access=1,
        helper=[sha(Path(m.__file__))for m in (value_foilworth,value_backcast,value_foilread)],
        program=sha(Path(__file__)))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES)
    s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)

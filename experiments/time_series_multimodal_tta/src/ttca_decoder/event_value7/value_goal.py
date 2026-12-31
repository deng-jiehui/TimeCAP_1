"""Ask the original 9B writer again, changing only the availability of previously tested facts."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEEDS,SEED,SETUP,read,sha,publish,Path,digest,utc,
                         monotonic,ArgumentParser,np,Counter,lru_cache,data,targets)
from value_index import queries,PROMPTS,clean
from value_unique import schedule,path as release
from value_triggers import experience,order,memory,words,EPS
from value_writer import w,state
from value_extend import register
from replay_data import Model,hardware,ready,flock,LOCK_EX,LOCK_NB,LIMIT,REVISION,SYSTEM
from contextlib import ExitStack
from unittest.mock import patch
import re

NAME='facts'
ROOT=OUT/'catalogue/queries'
CACHE_DIR=CACHE/'testable'
CAP=3
MATERIAL=1.e-6
# Select reusable, meaningful words from previous publisher labels, not realized values.
GRAMMAR={'total','of','the','sum','maximum','min','max','specified','mean','about','number','said','week',
          'weeks','month','months','year','years','during','through','around','new','current','report','data'}


def specific(s):
    return any(x not in GRAMMAR for x in words(s))


def title(h,k):
    return h.get(k,{}).get('description','')


def bids(t,stage,p,cut,mode='history'):
    proposals=[]
    h=experience(stage)[t][mode]
    data_=schedule(stage)[t]['observed' if mode=='history' else 'shuffle']
    assert data_['last']<cut and all(x['last']<cut for x in h.values())
    used=set()
    # Numerical hypotheses have to pass independent release support and both earlier time checks.
    for item in data_['best']:
        proposal=' '.join(item['key'].split()[1:-1])
        k=item['source']
        if not specific(proposal) or item['cost']<=MATERIAL:continue
        if any(set(words(proposal))<=set(words(a)) or set(words(a))<=set(words(proposal))for a in used):continue
        used.add(proposal)
        priority=min(item['cost'],item['middle'])
        msg=clean(title(h,k)+' '+proposal)
        proposals.append((priority,k,msg,'measurement'))
    # Prose cues must complement both the prior and an automatic question at the same historical issue.
    for score,context in order(t,stage,mode,p):
        if score<=MATERIAL:continue
        k=context['topic']
        label=context['description'] or k.replace('_',' ')
        cues=[kw for kw,profit in context['terms']if specific(kw) and profit>0]
        if not cues:continue
        msg=clean(label+' '+', '.join(cues[:2]))
        proposals.append((score,k,msg,'phrase'))
    return sorted(proposals,key=lambda r:-r[0])



def focus(t,stage,z,i,items):
    """Would an unusual measurement be capable of changing the current choice? No current article."""
    from value_schemas import basis,revision
    from value_contrast import condition
    p=z['p'][:,i]
    off=z['off'][:,i]
    slope=z['slope'][:,i]
    price=np.mean(off+slope*p,axis=0)
    ranking=np.argsort(-price,kind='stable')
    begin,second=ranking[:2]
    classes=SPEC[t]['classes']
    by_message={}
    ledger=schedule(stage)[t]['observed']['best']
    for rate,channel,request,kind in items:
        if kind!='measurement':
            by_message[request]=(rate,channel,request,kind,None)
            continue
        record=next(r for r in ledger if r['source']==channel and
              request.endswith(' '.join(r['key'].split()[1:-1])))
        f=record['complete']
        val=basis(p.mean(0)[None])[0]@np.asarray(f['offset'])
        # Expected value for a historical prior with these probabilities, not an observation.
        signs=np.array([-1.,1.])
        typical=val+signs*np.sqrt(f['risk'])
        if record['key'].startswith('percent '):
            typical=(np.clip(f['average']+f['scale']*typical,0.,1.)-f['average'])/f['scale']
        delta=(typical-val)[:,None]*np.asarray(f['value'])
        q=condition(p[None],revision(p,delta,1.)[:,None,:])
        # Contrast plausible, equally sized departures under the real decoder.
        costs=(off[None]+slope[None]*q).mean(1)
        change=costs[:,second]-costs[:,begin]-(price[second]-price[begin])
        sign=int(np.argmax(change))
        bid=rate*max(0.,float(change[sign]))/max(EPS,float(slope.mean()))
        if bid>EPS:
            by_message[request]=(bid,channel,request,kind,'lower'if sign==0 else 'higher')
    values=sorted(by_message.values(),key=lambda r:-r[0])
    distinct=[];covered=set()
    for entry in values:
        if entry[1]in covered:continue
        covered.add(entry[1])
        distinct.append(entry)
    return distinct[:CAP],classes[begin],classes[second]


def discussion(entries,best,second):
    if not entries:return ''
    return ('\nA record from already settled forecasts. Earlier reports sometimes reduced forecast error. '
        'The present decision favors '+best+'. Look for evidence that could instead favor '+second+'. '
        'Potential checks in order of expected value: '+' | '.join(r[2]+(' (check if '+r[4]+' than usual)' if r[4]else '')for r in entries)+
        '. These are clues, not current facts. Decide which, if any, addresses this question. '
        'If none is applicable return STOP. Otherwise name the precise measurement, place and publication '
        'in your query. You can pursue another observation if it better tests the forecast.\n')


def experiment(t,stage,i):
    z=data(t)
    uid=str(z['ids'][i])
    p=z['p'][:,i].mean(0)
    cut=int(z['times'][i])
    assert cut>0
    entries,best,second=focus(t,stage,z,i,bids(t,stage,p,cut))
    with patch.object(w,'state',state):
        prior=w.prompt(t,stage,i)
    origin=state(t,stage,i)
    assert prior.startswith(origin)
    # This is the *only* intervention in the free prompt. An empty memory retains the original text.
    message=origin+discussion(entries,best,second)+prior[len(origin):]
    text=SPEC[t]['question']
    formula=clean(text+' '+entries[0][2]) if entries else text
    return message,dict(task=t,id=uid,t=cut,candidates=entries,template=formula,present=best,rival=second,
                  changed=message!=prior,same_prompt=Model.key(prior,0))


def result(stage):
    return ROOT/stage/'terms.json'


def config(stage):
    return dict(hypotheses=sha(release(stage)),earnings=sha(memory(stage)),source=sha(Path(__file__)),
              seed=SEED,model=REVISION,tokens=LIMIT,temperature=0,top_p=1,system=digest(SYSTEM),
              original=digest(list(queries(stage))),epsilon=MATERIAL,max_candidates=CAP)


def prepare(stage):
    jobs={};rows=[]
    for t,i in targets(stage):
        msg,entry=experiment(t,stage,i)
        key=Model.key(msg,0)
        if entry['changed']:
            assert jobs.setdefault(key,(msg,0))==(msg,0)
        rows.append(dict(entry,key=key))
    print(utc(),stage,'offers',Counter((r['task'],r['changed'])for r in rows),'new prompts',len(jobs))
    return rows,jobs

def run(stage,physical):
    from value_writer import rows as initial
    tic=monotonic()
    dest=result(stage)
    spec=config(stage)
    if ready(dest,spec):return
    rows,queue=prepare(stage)
    anchors=initial(stage,w.INIT)
    for row,old in zip(rows,anchors,strict=True):
        assert row['same_prompt']==old['key'] and old['id']==row['id']
        if not row['changed']:assert row['key']==row['same_prompt']
    if physical is None:return
    assert not (OUT/'frozen.json').exists()
    CACHE_DIR.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        handle=stack.enter_context((CACHE_DIR/(stage+'.lock')).open('a+'))
        flock(handle,LOCK_EX|LOCK_NB)
        if ready(dest,spec):return
        answers={};device=None
        if queue:
            # Physical 0/1 map to CUDA 2/3; verify bus and type before loading weights.
            hardware(physical)
            model=Model(CACHE_DIR/(stage+'.sqlite'),physical)
            stack.callback(model.close)
            device=model.device
            answers=dict(model.run(stage+' fact requests',list(queue.values())))
            assert set(answers)==set(queue)
        for row,old in zip(rows,anchors,strict=True):
            reply=answers[row['key']] if row['changed']else old['raw']
            status,query=w.decode(reply)
            row.update(status=status,query=query,raw=reply,different=old['query']!=query)
        tally=Counter(r['status']for r in rows)
        publish(dest,dict(spec=spec,rows=rows,digest=digest(rows),new=len(answers),gpu=device,
              counts=dict(tally),utc=utc(),seconds=monotonic()-tic))
        print(utc(),stage,dict(tally),'changed',sum(r['different']for r in rows))


@lru_cache(None)
def proposals(stage):
    obj=read(result(stage))
    assert obj['spec']==config(stage) and obj['digest']==digest(obj['rows'])
    return {r['id']:r for r in obj['rows']}


def seal(stage):
    plan=proposals(stage)
    def combine():
        for uid,r in plan.items():
            pairs={'suggestion':('search',r['template']),'free':(r['status'],r['query'])}
            yield uid,pairs
    register(stage,NAME,dict(prompts=sha(result(stage))),combine())


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('cal','review'))
    cli.add_argument('action',choices=['write','register'])
    cli.add_argument('--physical',type=int,choices=(0,1))
    args=cli.parse_args()
    if args.action=='write':run(args.stage,args.physical)
    if args.action=='register':seal(args.stage)

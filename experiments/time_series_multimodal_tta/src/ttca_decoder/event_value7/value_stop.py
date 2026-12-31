"""Implement decision-time STOP and compare alternatives on that exact schedule."""
from value_data import (np,read,sha,Path,SEEDS,TASKS,OUT,publish,utc,table,digest,lru_cache,ArgumentParser,
                        monotonic,Counter)
from value_experience import (post,unified,BASE,held,header,requests,execute,STAGES,affordable,spec,
                              notes_file,absent,freeze,review_calibration)
from value_reflect import ROOT,MODES,w
from value_panel import TITLE,PROMPTS
from value_views import mark
import value_trials as trials
import re

ROUTES=STAGES['reflect']
COSTS=ROOT/'scheduling'
DATE=re.compile(r'\b(?:19\d\d|20\d\d)\b')
CMD=re.compile(r'(?i)^(?:please\s+)?(?:find|search|check|show me|look up|verify)\b')


def decision(rule):
    # Accept one reusable test or an explicit stop. Refuse prose in the policy slot.
    raw=rule.strip(' \n\t.*"')
    if raw.upper()=='STOP':return 'stop'
    if raw.lower().startswith('verify ') and len(raw.split())>2:return 'ask'
    return 'invalid'


@lru_cache(None)
def policy(stage):
    src=read(notes_file(stage))
    assert src['digest']==digest([src['policies'],src['cases']])
    return src


def proposed(stage,mode,uid):
    x=policy(stage)
    token=x['cases'][uid][mode]['token']
    row=x['policies'][token]
    assert row['mode']==mode
    return decision(row['rule'])


def plan(ids,stage,mode):
    # No current document, its presence, its cost, the writer's output or the outcome can change this mask.
    a=np.array([proposed(stage,mode,s)=='ask'for s in ids])
    return np.broadcast_to(a,(len(SEEDS),len(ids)))


def inspect(stage):
    start=monotonic()
    report=COSTS/stage/'complete.json'
    cfg=dict(inputs=sha(notes_file(stage)),agent=sha(Path(__file__)),questions=[
                 sha(ROOT/stage/(m+'_queries.json'))for m in MODES])
    if report.exists():
        assert read(report)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    items=[]
    for mode in MODES:
        packet=read(ROOT/stage/(mode+'_queries.json'))
        assert packet['digest']==digest(packet['rows'])
        for t in TASKS:
            tally=Counter()
            for row in packet['rows']:
                if row['t']!=t:continue
                c=proposed(stage,mode,row['id'])
                op,q=w.decode(row['raw'])
                assert op==row['status'] and q==row['query']
                tally[c]+=1
                if op=='search'and c=='stop':tally['counterfactual']+=1
                if c=='ask':
                    tally['writer_'+op]+=1
                    if op=='search':
                        tally['year']+=bool(DATE.search(q))
                        tally['command']+=bool(CMD.search(q))
                        tally['length']+=int(not 6<=len(q.split())<=16)
                        tally['tokens']+=len(q.split())
            fields=('stop','invalid','ask','counterfactual','writer_search','writer_invalid',
                    'writer_stop','year','command','length','tokens')
            items.append(dict(task=t,mode=mode,**{k:tally[k]for k in fields}))
    for m in MODES:
        print(m,{k:sum(r[k]for r in items if r['mode']==m)for k in fields})
    publish(report,dict(spec=cfg,counts=table(report.with_suffix('.csv'),items),utc=utc(),seconds=monotonic()-start))

def comparisons(z,req,stage,est):
    schedule=plan(z['ids'],stage,'history')
    distorted=plan(z['ids'],stage,'randomize')
    query=req['history_free']
    active=np.where(schedule,query,-1)
    do=lambda index,**args:execute(z,index,est,**args)
    current=do(active)
    sent=current['request']>=0
    exact=lambda index:np.where(sent,index,-1)
    valid=held(z,query,schedule)
    np.testing.assert_array_equal(valid,current['request'])
    result=dict(fixed=absent(z),agent=current,
         force_search=do(query),force_use=do(active,guard=False),neither=do(query,guard=False),
         perturbed=do(np.where(distorted,req['randomize_free'],-1)),
         legacy=do(np.where(affordable(z,stage,'history'),query,-1)),
         offset=do(active,past=True,align=current),lag=do(active,substitute=True,align=current),
         mask=do(active,mode=TITLE),header=header(z,active),instant=do(active,fraction=1.,guard=False))
    for name,index in req.items():
        if name in ('history_free','rerank_skip'):continue
        v=exact(index)
        out=do(v)
        if name in ('target','history','public','history_automatic','randomize_automatic'):
            np.testing.assert_array_equal(out['request']>=0,sent)
        result[name]=out
    np.testing.assert_array_equal(schedule,current['asked'])
    np.testing.assert_array_equal(z['p'],result['mask']['p'])
    for k in ('p','pred'):
        np.testing.assert_array_equal(current[k][~schedule],z[k][~schedule])
    return result


def collect(t,stage):
    z,names=unified(t,stage,ROUTES)
    req=requests(z,names,stage,'reflect')
    return comparisons(z,req,stage,post(z,stage))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    inspect(a.stage)
    if not a.inspect:
        config=dict(parent=spec(a.stage,'reflect'),policy=sha(COSTS/a.stage/'complete.json'))
        freeze('stop',a.stage,config,collect)
        if a.stage=='cal':review_calibration('stop')

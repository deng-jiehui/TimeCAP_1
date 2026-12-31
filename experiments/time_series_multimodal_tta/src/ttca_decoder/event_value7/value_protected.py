"""Compile a learned, auditable field and a free-text refinement into a single request before lookup."""
from value_data import (TASKS,SPEC,OUT,SEEDS,Path,read,sha,utc,monotonic,digest,publish,ArgumentParser,
                         Counter,lru_cache,np,data)
from value_goal import proposals,result,bids,clean
from value_index import queries
from value_extend import register
from value_triggers import words,EPS
from value_unique import schedule
from value_stop import DATE
from value_views import BASE
import re


NAME='constraint'
ROOT=OUT/'catalogue'/NAME


def combine(cue,free):
    """The empirical cue is copied verbatim even when the writer paraphrases it incorrectly."""
    if not cue:return free
    prefix=clean(cue)
    # Preserve the writer's geographical, temporal, and event-specific information.
    included=set(re.findall(r'\w+',prefix.lower()))
    tokens=[w for w in free.split()if re.sub(r'\W','',w.lower())not in included]
    full=clean(prefix+' '+' '.join(tokens))
    assert full.startswith(prefix)
    return full


def automatic(t,stage,mode,prior):
    rows=schedule(stage)[t]['observed'if mode=='history'else'shuffle']
    assert rows['last']<prior
    # A single, as-of automatic plan independent of the currently favoured class and the LLM proposal.
    choices=bids(t,stage,np.ones(len(SPEC[t]['classes']))/len(SPEC[t]['classes']),prior,mode)
    return choices[0][2] if choices else ''


def compile_queries(r,basic,straight,noise):
    cue=r['candidates'][0][2]if r['candidates']else ''
    init,text=basic['initial']
    action,free=r['status'],r['query']
    target=basic['target'][1]
    assert r['template']==clean(target+' '+cue)
    def issue(status,msg,subject):
        return (status,combine(subject,msg) if status=='search' else '')
    return dict(protected=issue(action,free,cue),untaught=issue(init,text,cue),
                auto=('search',combine(straight,target)),permuted=issue(init,text,noise))


def manifest(stage):return ROOT/stage/'schedule.json'


def make(stage):
    tick=monotonic()
    base=list(queries(stage))
    spec=dict(source=sha(Path(__file__)),inputs=[sha(result(stage)),digest(base)],
             policy='freeze topics, then propose, then retrieve at most once')
    path=manifest(stage)
    if path.exists():
        assert read(path)['spec']==spec
        decisions(stage)
        return
    assert not (OUT/'frozen.json').exists()
    values=proposals(stage)
    rows=[];past={};tally=Counter()
    for uid,basic in base:
        r=values[uid]
        t=r['task']
        if t not in past:
            past[t]=[automatic(t,stage,mode,r['t'])for mode in ('history','shuffle')]
        req=compile_queries(r,basic,*past[t])
        params=r['candidates']
        target=params[0][2]if params else ''
        rows.append(dict(id=uid,task=t,t=r['t'],cue=target,initial=basic['initial'][1],queries=req))
        tally['all']+=1
        tally['protected']+=int(target!='')
        tally['year']+=int(bool(DATE.search(req['protected'][1])))
        tally['rephrased']+=int(req['protected']!=req['untaught'])
    print(utc(),stage,dict(tally))
    publish(path,dict(spec=spec,control=past,rows=rows,digest=digest(rows),counts=dict(tally),
                        utc=utc(),seconds=monotonic()-tick))


@lru_cache(None)
def decisions(stage):
    content=read(manifest(stage))
    assert content['digest']==digest(content['rows'])
    assert content['spec']['source']==sha(Path(__file__)) and content['spec']['inputs'][0]==sha(result(stage))
    return content['rows']


def seal(stage):
    make(stage)
    stream=((r['id'],{k:tuple(v)for k,v in r['queries'].items()})for r in decisions(stage))
    register(stage,NAME,dict(questions=sha(manifest(stage))),stream)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    seal(p.parse_args().stage)

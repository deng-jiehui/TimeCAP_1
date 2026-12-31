"""Generate unconstrained topics before retrieval. There is no delegate-to-automatic training target."""
from contextlib import nullcontext
from unittest.mock import patch
import re
from replay_data import (OUT, CACHE, PARTS, SPEC, SEEDS, SEED, SYSTEM, LIMIT, REVISION,
       FROZEN, SETUP, HERE, sha, utc, read, publish, digest, check, data, each, stamp, clean,
       hardware, Model, ArgumentParser, monotonic, ready, Path, Counter, flock, LOCK_EX, LOCK_NB)
from replay_archive import MANIFEST, attributes
from opening import context
import sqlite3

ASK=OUT/'questions'
INIT='initial'
ALT='different'
LABEL='prefer'
NOISE='reverse'
DATE=re.compile(r'\b(?:19|20)\d\d\b|\b\d{1,2}[/.-]\d{1,2}(?:[/.-]\d+)?\b')


def state(t,s,i):
    z=data(t,s)
    _,start,end=attributes(t,s,i)
    return context(t,z,i)+f'\nForecast interval: {stamp(start)} through, but excluding, {stamp(end)}.'


def prompt(t,s,i,earlier=''):
    problem=state(t,s,i)
    aim=('Which new report could most change the forecast? Identify one concrete development, '
         'the affected target or location and a fact to verify. Seek information missing from the '
         'history. Distinguish the region from its surroundings and the forecast interval from later periods. '
         'Use words likely to occur in a contemporaneous bulletin or news story. Do not assume an outcome.')
    if earlier:
        aim+=('\nAnother researcher proposed: '+clean(earlier)+'\nExplore a DIFFERENT mechanism or '
              'contradictory development. Do not just rephrase their search.')
    return (problem+'\nYou have one search of public records published by the cutoff. '+aim+
        '\nWrite one free English search query of 6 to 16 words. Do not include dates, a link, '
        'numbers, a command, an answer or an explanation. Return only the search words. '
        'If no useful search is plausible, return STOP.')


def decode(text):
    s=clean(text).strip('.* "`')
    if s.upper()=='STOP':
        return 'stop',''
    if not s or len(text.strip().splitlines())!=1 or re.search(r'(?:https?:|www\.|[<>|{}])',text):
        return 'invalid',''
    s=re.sub(r'^(?:search(?: query| terms)?|query|keywords)\s*:\s*','',s,flags=re.I)
    if not re.search(r'[a-zA-Z]',s) or s.lower().startswith(('sorry','i cannot','i can\'t')):
        return 'invalid',''
    # A year is not a publication date. It cannot expand the set of admissible documents.
    return 'search',s


def name(policy,seed):
    return policy if seed is None else policy+'_'+str(seed)


def filename(part,tag):
    return ASK/part/(tag+'.json')


def rows(part,tag):
    result=read(filename(part,tag))
    assert result['spec']['base']==sha(SETUP) and result['spec']['writer']==sha(Path(__file__))
    assert result['spec']['archive']==sha(MANIFEST)
    assert len(result['rows'])==check()['counts'][part]
    return result['rows']


def spec(part,tag,checkpoint,earlier):
    return dict(base=sha(SETUP),archive=sha(MANIFEST),part=part,tag=tag,checkpoint=checkpoint,
                writer=sha(Path(__file__)),earlier=earlier,model=REVISION,system=digest(SYSTEM),
                seed=SEED,temperature=0,top_p=1,max_tokens=LIMIT)


def write(llm,part,tag,weight=None):
    earlier=rows(part,INIT) if tag==ALT else None
    signature=spec(part,tag,sha(weight) if weight else None,sha(filename(part,INIT)) if earlier else None)
    path=filename(part,tag)
    if ready(path,signature):
        return
    started=monotonic()
    origins=list(each(part))
    jobs=[(prompt(t,part,i,earlier[j]['raw'] if earlier else ''),0)for j,(t,i) in enumerate(origins)]
    adapter=keyer=nullcontext()
    if weight is not None:
        from query_lora import load_adapter,intercept
        adapter=intercept(llm.model,load_adapter(llm.model,weight).eval())
        keyer=patch.object(llm,'key',lambda q,n:digest([signature['checkpoint'],Model.key(q,n)]))
    with adapter,keyer:
        answers=llm.run(part+' '+tag,jobs)
    result=[]
    for (t,i),(h,txt),(msg,n) in zip(origins,answers,jobs,strict=True):
        z=data(t,part)
        status,q=decode(txt)
        key=Model.key(msg,n)
        assert h==(digest([signature['checkpoint'],key]) if weight else key)
        result.append(dict(id=str(z['ids'][i]),t=t,i=i,cut=int(z['times'][i]),key=h,status=status,
             query=q,raw=txt,date=bool(DATE.search(txt)),words=len(q.split())))
    counts=dict(Counter(r['status'] for r in result))
    publish(path,dict(spec=signature,rows=result,counts=counts,utc=utc(),seconds=monotonic()-started,
           gpu=llm.device))
    print(utc(),part,tag,counts,flush=True)


def generate(part,tasks,physical,dbtag):
    check()
    assert not FROZEN.exists() and part in PARTS and MANIFEST.exists()
    folder=CACHE/'questions'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(part+'_'+dbtag+'.lock')).open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if all(filename(part,tag).exists() for tag,w in tasks):
            for tag,w in tasks:
                assert ready(filename(part,tag),spec(part,tag,sha(w) if w else None,
                     sha(filename(part,INIT)) if tag==ALT else None))
            print('verified prior queries',part,dbtag)
            return
        # ustc maps RTX 3090 0/1 to CUDA 2/3; hardware, visibility and UUID checked before model load.
        hardware(physical)
        llm=Model(folder/(part+'_'+dbtag+'.sqlite'),physical)
        llm.model.requires_grad_(False)
        try:
            for tag,w in tasks:
                write(llm,part,tag,w)
        finally:
            llm.close()


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('part',choices=PARTS)
    cli.add_argument('--physical',type=int,choices=(0,1),required=True)
    arg=cli.parse_args()
    generate(arg.part,[(INIT,None)]+([(ALT,None)] if arg.part!='replay' else []),arg.physical,'base')

"""Identify one required term per expression, with the same prompt for all query writers."""
from value_clippingask import (TASKS,SEEDS,SEED,Path,sha,read,publish,utc,Counter,lru_cache,
    SPEC,ArgumentParser,run,done_path,digest,REVISION,LIMIT,SYSTEM,ROOT)
from value_clippingtrade import market,DONE
import value_clippingask,value_clippingtrade,value_incrementask

ROLE='required_term_query'
MARK=ROOT/'required_term.json'
ASK=('A previous search matched unrelated items whenever ANY single word appeared. '
     'From the search terms below choose the ONE that best identifies the subject of the news '
     'and separates it from unrelated reporting. Prefer its distinct name or entity over a '
     'general change, unit or metric. A match will also need at least one other term from the '
     'list in the same document. Use only one word copied literally from the list. '
     'No punctuation or explanations. If no term identifies a subject, return STOP.')


def role(raw,words):
    v=raw.strip().strip('"\x60 .').lower()
    if v=='stop':return 'stop',''
    if v in words:return 'ok',v
    return 'invalid',''


def context(t,words):
    return '\n'.join([SPEC[t]['question'],ASK,'Search terms: '+' '.join(words)])


def tasks():
    return {t:{str(i):{ROLE:context(t,w)}for i,w in enumerate(market(t)[1])}for t in TASKS}


def header():
    return dict(source=sha(Path(__file__)),expressions=sha(DONE),
          code=[sha(Path(x.__file__))for x in (value_clippingtrade,value_clippingask,value_incrementask)],
          model=REVISION,seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,limit=LIMIT,system=digest(SYSTEM))


@lru_cache(1)
def finish():
    cfg=header();f=done_path(ROOT,ROLE)
    if not MARK.exists():
        u=run(ROLE,cfg,tasks);rows={}
        for t in TASKS:
            v=[]
            for j,w in enumerate(market(t)[1]):
                raw=u[t][str(j)][ROLE];state,head=role(raw,w)
                v.append(dict(words=w,head=head,state=state,answer=raw))
            rows[t]=v
        publish(MARK,dict(cfg=cfg,answers=sha(f),entries=rows,digest=digest(rows),utc=utc()))
    m=read(MARK)
    assert m['cfg']==cfg and m['answers']==sha(f)and m['digest']==digest(m['entries'])
    return m['entries']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    c=p.parse_args()
    if c.action=='finish':
        for t,rows in finish().items():print(t,Counter(d['state']for d in rows))
    else:
        assert (c.action=='compute')==(c.physical is not None)
        run(ROLE,header(),tasks,c.physical,c.action=='prepare')

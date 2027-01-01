"""Expand the topic vocabulary only with measurements already seen at a resolved training origin."""
from value_twins import (directory,readings,TASKS,limit,receipt_for,signature,Path,sha,read,digest,
           source_free,BASE,ArgumentParser,lru_cache,SPEC,FOLDER)
from value_mechanisms import Model,prompts,premises,TARGET,frozen
import value_mechanisms as mentor
from unittest.mock import patch

DEST=FOLDER/'relevance.json'


def contract():
    return dict(prior=frozen(),code=sha(Path(__file__)),available=sha(receipt_for('fit')),
            vocabulary=sha(TARGET),provider=sha(Path(mentor.__file__)))


def plan():
    bank=directory()['facts']
    rows=[];queue={}
    for t in TASKS:
        old=premises(t)
        z=source_free(t,'fit',BASE)
        for name,x in sorted(readings(t,'fit').items()):
            if name in old:continue
            good=(z['end'][x['i']]<limit(t,'cal'))&x['observed']
            i=good.nonzero()[0]
            if not len(i):continue
            j=i[-1]
            fact=bank[x['ref'][j]]
            desc=' '.join((fact['title'],fact['issuer'],', '.join(sorted(fact['fields'])[:12])))
            keys=[]
            for msg,n in prompts(SPEC[t]['question'],desc):
                key=Model.key(msg,n)
                assert queue.setdefault(key,(msg,n))==(msg,n)
                keys.append(key)
            rows.append(dict(task=t,source=name,description=desc,title=fact['title'],
                             until=int(z['end'][x['i'][j]]),keys=keys))
    return rows,queue


@lru_cache(7)
def topics(t):
    book=read(DEST)
    assert book['spec']==contract()and book['digest']==digest(book['rows'])
    new={r['source']:r for r in book['rows']if r['task']==t}
    assert not set(new)&set(premises(t))
    return dict(premises(t),**new)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    # Reuse the parent's cache and its verification of logical 2/3 for physical RTX 3090 0/1.
    rows=plan()
    with patch.multiple(mentor,TARGET=DEST,frozen=contract,plan=lambda:rows):
        mentor.run(a.physical)

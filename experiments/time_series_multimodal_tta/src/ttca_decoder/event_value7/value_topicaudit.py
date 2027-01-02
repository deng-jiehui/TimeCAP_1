"""Descriptive coding of 72 distinct training proposals. Never imported by prediction code.
The checksum includes the exact service, question and measurements. Ratings use no outcomes.
"""
from value_topicmore import expansion,APPEND,ROOT_,SEED,sha,Path,table,publish,read,utc,monotonic,Counter,ArgumentParser
from hashlib import sha256
import json

SHA='921cddd5f6a3cccfb0c05dbc44b6c1696c0857c82de37b6317d7ec2c15f9dc6e'
AUDIT=ROOT_/'meaning.json'
# One investigator's conservative reading of the measurement descriptions, not independent ground truth.
MEASURED=(0,1,42,43,44,49,50,54,55,58,59,62,64,66,67)
RELATED=(2,12,45,46,47,48,56,57,60,61,63,65,68,69,70,71)
MISMATCH=(3,4,5,6,7,8,9,10,11,51,52,53)
MENTION=tuple(range(13,42))


def key(r):return r['kind'],r['topic'].lower(),tuple(sorted(r['positive']+r['negative']))


def codes(proposals):
    keys=sorted(set(key(r)for r in proposals if r['result']=='valid'))
    m=sha256(json.dumps(keys,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
    if m!=SHA:raise ValueError('different proposals require a separate review')
    labels={j:k for k,v in [('measured',MEASURED),('related',RELATED),('mismatch',MISMATCH),
                             ('mentions',MENTION)]for j in v}
    assert sorted(labels)==list(range(len(keys)))and len(keys)==sum(map(len,(MEASURED,RELATED,MISMATCH,MENTION)))
    return {v:(i,labels[i])for i,v in enumerate(keys)}


def review():
    tic=monotonic();g=expansion();lookup=codes(g)
    spec=dict(code=sha(Path(__file__)),hash=SHA,seed=SEED,proposals=sha(APPEND))
    if not AUDIT.exists():
        out=[]
        for r in g:
            j,label=lookup[key(r)]if r['result']=='valid'else (-1,'invalid')
            out.append(dict(task=r['t'],slot=r['slot'],arm=r['arm'],topic=r['topic'],kind=r['kind'],
                      offered=r['source'],terms=r['generated'],item=j,review=label))
        counts={a:dict(Counter(v['review']for v in out if v['arm']==a))for a in sorted(set(r['arm']for r in g))}
        publish(AUDIT,dict(spec=spec,table=table(AUDIT.with_suffix('.csv'),out),counts=counts,
              seconds=monotonic()-tic,utc=utc()))
    a=read(AUDIT)
    assert a['spec']==spec and a['table']==sha(AUDIT.with_suffix('.csv'))
    print(a['counts'])


if __name__=='__main__':
    ArgumentParser().parse_args();review()

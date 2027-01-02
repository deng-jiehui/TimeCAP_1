"""Later, pre-outcome proposals: independently substitute learned topics and learned wording."""
from value_cluestory import (np,Path,sha,ArgumentParser,info,eligible,LATER,query,phrase,
     TEXT,TOPIC,QUOTE,BOTH,tag,execute,protocols,values,score,mark,doc,data,DECLINE,FIELD,PUBLIC)
from value_clueteach import (ACTUAL,CONCEAL,PLACEBO,INDEPENDENT,MAIN,OTHER,ARMS,OUTCOME,decode)
import value_cluestory,value_clueteach

STUDY='earned_narratives'
NEW_TOPIC='earned_subject_hidden_phrase'
NEW_WORD='hidden_subject_earned_phrase'
ARMS_TEXT=tuple(tag(k,w)for k in ARMS for w in (TEXT if k in MAIN else (BOTH,)))+(NEW_TOPIC,NEW_WORD)
SWAPS=(tag(CONCEAL,BOTH),NEW_TOPIC,NEW_WORD,tag(ACTUAL,BOTH))


def assemble(records):
    """If one writer declined, cross substitution is impossible. Never conduct an extra search in its place."""
    assert set(records)==set(ARMS)
    pieces={k:phrase(records[k])for k in ARMS}
    q={tag(k,w):v for k in ARMS for w,v in pieces[k].items()if k in MAIN or w==BOTH}
    def cross(a,b):
        if not (pieces[a][BOTH] and pieces[b][BOTH]):return ''
        return query(records[a]['topic']+'. '+records[b]['phrase'])
    q.update({NEW_TOPIC:cross(ACTUAL,CONCEAL),NEW_WORD:cross(CONCEAL,ACTUAL)})
    assert tuple(q)==ARMS_TEXT
    return q


def requests(label,t,s):
    assert label==STUDY and s==LATER and t in eligible()
    z=info(t,s);v=decode()[t]
    assert set(map(str,z['ids']))==set(v)
    return [assemble(v[str(uid)])for uid in z['ids']]


def config(label,s):
    assert label==STUDY and s==LATER
    files=[sha(Path(m.__file__))for m in (value_cluestory,value_clueteach)]
    return protocols(label,s,ARMS_TEXT,[sha(Path(__file__)),sha(OUTCOME),*files])|dict(
       coverage='eligible C1 and C2 plus silent negative controls',prefix=False,
       cross=list(SWAPS),unit='one report per executed request')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','encode','search','inspect','read'))
    p.add_argument('--physical',type=int,choices=(0,1))
    r=p.parse_args()
    execute(r.action,STUDY,LATER,config,requests,r.physical)

"""Accept the exact code or an unambiguous verbatim prefix copied up to a full field boundary."""
from value_crossbind import (ISSUED,orders,receipt,archive,lru_cache,Counter,utc,ArgumentParser)
import value_crossbind


def recover(text,keys,offered,lines):
    # Never parse a refusal or an explanation by looking for the name somewhere in the text.
    s=text.strip()
    matches=[]
    for i in offered:
        key=keys[i]
        for line in lines:
            if not line.startswith(key+' | '):continue
            fields=line.split(' | ')
            if s in {' | '.join(fields[:k])for k in range(2,len(fields)+1)}:matches.append(i)
    return matches[0]if len(matches)==1 else -1


@lru_cache(1)
def decoded():
    out=[]
    for v in orders():
        k=v['source'];status=v['status']
        if status=='invalid':
            k=recover(v['reply'],archive(v['t'])['keys'],v['offered'],receipt(v).splitlines())
            if k>=0:status='copied'
        if v['status']=='stop':assert k<0
        out.append(v|dict(strict_choice=v['source'],source=k,status=status))
    return out


if __name__=='__main__':
    ArgumentParser().parse_args()
    rows=decoded()
    print(utc(),Counter((v['arm'],v['status'])for v in rows))

"""Materialize the signed retrieval ledger before the choice prompt requests its digest."""
from value_crosssearch import ArgumentParser,phrases,offered,RESOLVED,read,sha,utc,Counter


def build():
    p=phrases()
    results=offered()
    assert len(results)==len(p)
    assert all(all(r[k]==v for k,v in item.items())for item,r in zip(p,results))
    assert read(RESOLVED)['table']==sha(RESOLVED.with_suffix('.csv'))
    print(utc(),Counter((v['arm'],len(v['offered']))for v in results),flush=True)


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()

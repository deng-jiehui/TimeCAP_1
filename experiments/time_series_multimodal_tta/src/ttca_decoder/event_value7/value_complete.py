"""Resolve and verify the original retrieval manifests before creating the separate extension panels."""
from value_broadsheet import (PARTS,TASKS,MAIN,Path,read,report,queries,records,merged,patch,ArgumentParser)
import value_broadsheet as sheet


def collect(stage,policy):
    frozen=records(stage,policy)
    expected=queries(stage,policy)
    assert [r['id']for r in frozen]==[k for k,_ in expected]
    def verified(s,k):
        assert (s,k)==(stage,policy)
        return frozen
    with patch.object(sheet,'records',verified):
        sheet.collect(stage,policy)
    count=0
    for t in TASKS:
        z,names=merged(t,stage,policy)
        assert list(names)==list(expected[0][1])
        count+=len(z['ids'])
    print(stage,policy,len(frozen),'records',count,'aligned forecasts')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    p.add_argument('--policy',default=MAIN)
    a=p.parse_args()
    collect(a.stage,a.policy)

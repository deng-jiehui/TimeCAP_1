import unittest
from unittest.mock import patch
from value_localmenu import (proposals,alternatives,ORIGINAL_EFFECTS,REROUTE,EFFECTS,
     ORDERS,ALL,LEVELS,STATS,WAVE,Counter,blind)
import value_localmenu as procedure


class TestCandidateLists(unittest.TestCase):
    def test_disjoint_interventions(self):
        slot={('one',1):dict(t='one',slot=1,service='source',a=1,b=0,reason=1,answer=-1)}
        receipts={('one',1,side,k):dict(metric=-1,result=-1)for k in ALL for side in ORDERS}
        questions={('one',1,side,k):dict(result=-1,literal=-1)for k in (*LEVELS,STATS)for side in ORDERS}
        masked={key+(m,):q for key,q in questions.items()for m in blind.IDENTITIES}
        delivery={key+(m,):dict(strict=-1,literal=-1)for key in receipts for m in blind.IDENTITIES}
        with patch.object(procedure,'first',return_value=slot),\
             patch.object(procedure,'records',return_value=receipts),\
             patch.object(procedure,'topics',return_value=questions),\
             patch.object(procedure.value_listorder,'finish',return_value=[]),\
             patch.object(blind,'headings',return_value=masked),\
             patch.object(blind,'targets',return_value=delivery):
            old=proposals(WAVE);add=alternatives(WAVE)
        self.assertEqual(Counter(r['arm']for r in old),Counter(ORIGINAL_EFFECTS))
        self.assertEqual(Counter(r['arm']for r in add),Counter(REROUTE))
        self.assertEqual(Counter(r['arm']for r in old+add),Counter(EFFECTS))
        self.assertFalse(set(ORIGINAL_EFFECTS)&set(REROUTE))

if __name__=='__main__':unittest.main()

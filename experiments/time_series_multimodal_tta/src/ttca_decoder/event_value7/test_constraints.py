import unittest
import numpy as np
from itertools import product
from value_firmness import box,softmax,logits,posterior,MAXIMUM
from value_neweditions import past_clock


class Ledger(unittest.TestCase):
    def test_strictly_earlier_on_ties(self):
        a=np.array([1,3,4,4]);b=np.array([4,5,7,7])
        np.testing.assert_array_equal(past_clock(a,b),[3,4,5,5])
        with self.assertRaises(AssertionError):past_clock(a,b[::-1])

    def test_box_against_entire_cube(self):
        rng=np.random.default_rng(2026)
        for k in (2,3,6):
            p=softmax(rng.normal(0,3,(3,30,k)),axis=-1)
            z=dict(p=p,off=rng.uniform(-.25,.25,p.shape),slope=rng.uniform(.1,1.,p.shape))
            z['pred']=posterior(z,p)
            lo=box(z,MAXIMUM)
            all_=np.zeros_like(lo)
            for a in product((-MAXIMUM,MAXIMUM),repeat=k):
                label=posterior(z,softmax(logits(p)+np.array(a),axis=-1))
                all_|=np.eye(k,dtype=bool)[label]
            self.assertTrue((~all_|lo).all())
            # Corners alone are insufficient in multiclass problems. Check arbitrary interior values by LP.
            from scipy.optimize import linprog
            for i in range(0,30,4):
                prev=softmax(logits(p[0,i]))
                b=z['off'][0,i];a=z['slope'][0,i]
                for j in range(k):
                    system=(b[:,None]-b[j])+np.diag(a)-np.diag(a)[j]
                    test=linprog(np.zeros(k),A_ub=system,b_ub=np.zeros(k),
                           bounds=list(zip(prev/2,prev*2)),method='highs-ds',options={'threads':1})
                    self.assertEqual(test.success,bool(lo[0,i,j]))
            self.assertTrue((~lo|box(z,2*MAXIMUM)).all())

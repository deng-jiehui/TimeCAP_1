import unittest
import numpy as np
from value_dayinteraction import splice,same


class Reuse(unittest.TestCase):
    def test_days_and_all_seeds(self):
        a=dict(p=np.tile([.7,.3],(3,5,1)),pred=np.zeros((3,5),int))
        b=dict(p=np.tile([.1,.9],(3,5,1)),pred=np.ones((3,5),int))
        mask=np.arange(5)%2==0
        h=splice(mask,a,b)
        np.testing.assert_equal(h['p'][:,mask],a['p'][:,mask])
        np.testing.assert_equal(h['p'][:,~mask],b['p'][:,~mask])
        np.testing.assert_equal(h['pred'],h['p'].argmax(-1))
        same(splice(mask,a,b),splice(~mask,b,a))
        with self.assertRaises(AssertionError):splice(mask.astype(int),a,b)


if __name__=='__main__':unittest.main()

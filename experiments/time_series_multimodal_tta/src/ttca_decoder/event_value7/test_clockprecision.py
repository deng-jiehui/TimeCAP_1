import unittest
import numpy as np
from value_clockprecision import constant,repair,transfer


class ClockPrecisionTest(unittest.TestCase):
    def test_repeated_headline(self):
        rng=np.random.default_rng(2026)
        one=rng.normal(size=1024).astype('f')
        one/=np.linalg.norm(one)
        x=np.stack([np.repeat(one[None],1+i%24,axis=0).mean(0)for i in range(60)])
        self.assertTrue(constant(x,np.arange(50)))
        a=np.ones((10,2))*.1
        b,c,n=repair(a,x,[(np.arange(50),np.arange(50,60))])
        self.assertEqual((c,n),(10,10))
        self.assertFalse(b.any())
        self.assertFalse(transfer(np.full((60,2),.5),np.zeros(60,int),x,np.arange(50),np.arange(50,60),False).any())
        x[34]*=-1.
        b,c,n=repair(a,x,[(np.arange(50),np.arange(50,60))])
        self.assertEqual((c,n),(0,0))
        np.testing.assert_array_equal(b,a)


if __name__=='__main__':unittest.main()

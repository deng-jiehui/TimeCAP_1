import unittest
import numpy as np
import value_twinask as t

class ContrastQuery(unittest.TestCase):
    def test_stop(self):
        self.assertEqual(t.interpret('STOP.'),('stop','','',''))
        self.assertEqual(t.interpret('STOP | something else')[0],'invalid')

    def test_extract(self):
        self.assertEqual(t.interpret('Lower liquidity today | yesterday settlement'),
            ('ok','liquidity today','lower','yesterday settlement'))
        self.assertEqual(t.interpret('lower quoted volatility | NONE'),('ok','quoted volatility','lower',''))
        self.assertEqual(t.interpret('HIGHER one two | one two')[0],'invalid')
        self.assertEqual(t.interpret('HIGHER active returns | one | two')[0],'invalid')

    def test_alternate(self):
        r=np.array([[.8,.6],[1.,0.]])
        self.assertEqual(t.contrast(r,r[0]),[0,1])
        self.assertEqual(t.contrast(r,r[0],np.array([0.,1.])),[1,0])

if __name__=='__main__':
    unittest.main()

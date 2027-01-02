import unittest
from unittest.mock import patch
import numpy as np
import value_replyprobe as a


class TwoPeriodOutcome(unittest.TestCase):
    def test_per_period(self):
        n=a.ENOUGH
        data=dict(phase=np.repeat([0,1],n),brier=np.ones((2*n,4)),net=np.zeros((2*n,4)),
                  hit=np.ones((2*n,4),bool),active=np.ones((2*n,4),bool))
        data['active'][0,0]=False
        data['net'][-1,1]=-1.
        data['brier'][n:,2]=0.
        data['net'][0,3]=-1.e-14
        u,v=a.flags(data)
        self.assertEqual(u.tolist(),[False,True,True,True])
        self.assertEqual(v.tolist(),[True,False,False,True])

    def test_catalog_order(self):
        rows=[dict(key='A',kind='x',columns=['a','b']),dict(key='B',kind='x',columns=['b'])]
        with patch.object(a,'offer',return_value={'task':rows}):
            x=a.names('task')
            self.assertEqual([(r['key'],r['unit'],r['source'],r['column'])for r in x],
                 [('A',0,0,'a'),('A',1,0,'b'),('B',0,1,'b')])

    def test_maturity_fails_closed(self):
        z=dict(ids=np.array(['h']),p=np.ones((3,1,2))*.5,times=np.array([2]),end=np.array([2]))
        snap=dict(ids=z['ids'],offset=np.array([0,1]))
        with patch.multiple(a,enabled=lambda t:True,prior=lambda t,s:z,combine=lambda t:z,
                     responses=lambda *args:snap,records=lambda t:(None,snap['offset'])):
            with self.assertRaises(AssertionError):a.measured('x',a.CLOSE)


if __name__=='__main__':unittest.main()

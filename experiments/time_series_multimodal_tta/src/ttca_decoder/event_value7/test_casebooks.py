import unittest
from value_casebooks import classify,closing,announcement,pack,np,DAY
from value_caseweather import actual,summarize,COLUMNS


class Checks(unittest.TestCase):
    def test_isolation(self):
        t=20*DAY
        w=[(t+DAY*j,4.+j,'doc'+str(j))for j in (-3,-2,-1,1)]
        a=announcement(w,t,0,t+DAY)
        b=announcement(w,t,0,t+DAY+1)
        self.assertNotIn('y',a)
        self.assertTrue(b['y'][0])
        self.assertEqual(a['x'],b['x'])
        w[-1]=(w[-1][0],1.,'low')
        c=announcement(w,t,0,t+DAY+1)
        self.assertEqual(c['id'],a['id'])
        self.assertTrue(c['y'][1])
        self.assertEqual(c['x'],b['x'])
        self.assertLess(c['available'],t)

    def test_boundary(self):
        a=np.array([-1.1,-1.,-.1,0.,1.,1.1])
        label=classify(a)
        self.assertEqual(label[:,:3].argmax(1).tolist(),[0,1,1,1,1,2])
        np.testing.assert_equal(label[:,4],~label[:,1])
        x=np.full((3,15,5),np.nan)
        x[0,10,3]=7.;x[1,9,3]=3.;x[2,14,3]=42.
        np.testing.assert_allclose(closing(x,np.ones((3,15),bool)),[7.,np.nan,42.],equal_nan=True)

    def test_covered(self):
        y=np.zeros((1,4,17,6),np.int8)
        y[0,:,1,2]=1;y[0,2,8,0]=1
        y[0,0,:5]=-1
        y[0,1,:4]=-1
        ok,r=actual(y)
        self.assertEqual(ok.tolist(),[[False,True,True,True]])
        self.assertEqual(r[0,2,2],0)
        self.assertEqual(r[0,3,2],1)
        raw=np.full((1,25,len(COLUMNS)),np.nan)
        raw[0,1,COLUMNS.index('PPO')]=95.
        raw[0,2:,COLUMNS.index('PPO')]=0.
        raw[0,5,COLUMNS.index('P06')]=80.
        raw[0,7,COLUMNS.index('P06')]=10.
        result=summarize(raw,2)
        self.assertEqual(result[0,0],0.)
        self.assertEqual(result[0,14],10.)
        self.assertTrue(np.isnan(result[0,12]))

    def test_receipt(self):
        args=[np.array([['x']]),['a'],['a'],['b'],['r'],'one',np.zeros((1,1,1)),
              np.array([2]),np.array([[1]]),np.array([[1]]),np.array([[[0]]]),np.array([[3]])]
        pack(*args)
        with self.assertRaises(AssertionError):pack(*args[:-1],np.array([[2]]))
        args[8]=np.array([[2]])
        with self.assertRaises(AssertionError):pack(*args)


if __name__=='__main__':unittest.main()

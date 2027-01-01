import unittest
from value_fitcheck import average
from value_channels import latest,report,GUIDANCE
from value_skills import normalize,adjust,BOUND
from value_rehearse import schedule,move
from value_permit import purchase,select,rank,np


class Response(unittest.TestCase):
    def test_max_age(self):
        r=[dict(ts=t,key=i)for i,t in enumerate((1,8,16))]
        self.assertEqual(latest(r,[1,2,6,7,8,9,16],5),[None,r[0],r[0],None,None,r[1],None])

    def test_rank_future(self):
        h=np.arange(50.)[:,None]
        a,b=normalize(h,np.ones((2,1)))
        c,d=normalize(h,np.array([[1.],[1.e8]]))
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b[0],d[0])
        v=adjust(np.array([[2.,1.,-2.]]))
        self.assertAlmostEqual(np.ptp(v),BOUND)

    def test_precip(self):
        x={k:np.ones((1,24))for k in 'pop ice snow wet measurable spread temp ceiling'.split()}
        x['ice']*=0.
        q=report(GUIDANCE,x)
        self.assertEqual(q['liquid peak'][0],0.)
        self.assertEqual(q['solid peak'][0],1.)
        x['ice'][:]=np.nan
        self.assertTrue(np.isnan(report(GUIDANCE,x)['liquid peak'][0]))

    def test_letter_control(self):
        a=np.eye(3)
        self.assertTrue(average(a[[0,2,1]])['strict'])
        self.assertFalse(average(a[[0,0,0]])['strict'])
        self.assertTrue(average(a[[2,1,0]])['unrelated'])

    def test_one_bad_period(self):
        def period(n,b,f):return dict(n=60,split={k:dict(n=n,b=b,f=f)for k in ['-1','1']})
        good=period(30,1.,.01)
        for wrong in [period(30,1.,-.01),period(30,0.,.01),period(2,1.,.03)]:
            self.assertEqual(schedule([good,wrong])['gain'],0.)
        self.assertGreater(schedule([good,good])['gain'],0.)

    def test_unknown_title_is_unavailable(self):
        direct=np.array([[.9,.1],[.1,.9]])
        scores=np.array([[1.,0.],[0.,0.]])
        j,buy=purchase(direct,None,scores,'automatic',np.array([False,True]))
        self.assertFalse(buy.any())
        self.assertEqual(j.tolist(),[1,1])

    def test_true_retention(self):
        p=np.tile(np.array([[[.8,.2]]]),(3,5,1))
        z=dict(p=p,pred=np.zeros((3,5),int),off=p*0.,slope=p*0.+1.)
        plan=dict(action=np.array([-1,0,0,0,0]),ask=np.array([False,False,True,True,True]),
                  read=np.array([0]),direction=np.array([[.1,0.]]))
        effects=np.tile(np.array([-1.,1.]),(1,2,4,5,1))
        effects[:,:,:,3]*=-1.
        rows=dict(effect=effects,reports=np.array([[True,True,False,True,True]]))
        item=select(z,rows,plan)
        np.testing.assert_array_equal(item['p'][:,:4],p[:,:4])
        self.assertTrue((item['p'][:,-1]!=p[:,-1]).all())
        self.assertEqual(item['request'][0].tolist(),[-1,-1,0,0,0])
        self.assertEqual(item['observed'][0].tolist(),[False,False,False,True,True])
        hidden=select(z,rows,plan,hide=True)
        np.testing.assert_array_equal(p,hidden['p'])
        np.testing.assert_array_equal(item['request'],hidden['request'])

    def test_identity(self):
        p=np.array([[[0.,1.],[1.,0.]]])
        np.testing.assert_array_equal(move(p,np.zeros((2,2))),p)

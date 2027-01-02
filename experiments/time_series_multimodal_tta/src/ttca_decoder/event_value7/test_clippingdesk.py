"""Mechanical tests. No fitting feedback or calibration files are needed."""
import unittest
from unittest.mock import patch
from value_clippingedit import (np,SEED,REFERENCE,INVENTORY,PAID,HIDDEN,MOVED,DRAFTING,
    MAXIMUM,accept_topic,resolve,present,measure,sliced,observed,read_signal,standard,
    select,condition,shortlist,expand,MAX_TERMS)
from value_clippingask import subject,names
import value_clippingdesk as library


class EarliestIssues(unittest.TestCase):
    def test_cold_vs_repaired(self):
        topic='Nikkei 225 volatility'
        self.assertEqual(subject(topic)[0],'invalid')
        self.assertEqual(accept_topic(topic),('ok',topic))
        self.assertEqual(accept_topic('Release around 2023')[0],'invalid')
        self.assertFalse(resolve('STOP')[1])
        self.assertEqual(names('rain rain snow wind')[0],'invalid')
        self.assertEqual(resolve('rain rain snow wind'),('collapsed',['rain','snow','wind']))
        self.assertFalse(resolve('rain OR storm ; then sell')[1])
        self.assertEqual(resolve('rain or showers')[1],['rain','showers'])
        self.assertEqual(resolve('one two three four five six seven')[0],'invalid')
        self.assertFalse(resolve('STOP do not search')[1])

    def test_reward_hidden_only(self):
        d=dict(visible=3,n=19,gain=.2,net=-1.,terms=['credit','sales'])
        a,b,c=[present(d,k)for k in [PAID,HIDDEN,MOVED]]
        for s in [a,b,c]:self.assertIn('credit sales',s);self.assertIn('3/19',s)
        self.assertIn('+10.526',a);self.assertNotIn('10.526',b);self.assertIn('-10.526',c)
        self.assertIn('-1.00',a);self.assertIn('+1.00',c)

    def test_exposure(self):
        self.assertTrue(np.isnan(measure(np.array([0]),np.array([0]))[0]))
        self.assertEqual(measure(np.array([0]),np.array([70]))[0],0)
        r=[dict(size=np.array([100,100]),at=np.array([5,7]),documents=np.array([1,1]))]
        with patch.object(library,'counts',return_value=np.array([[2,5],[0,7]])):
            x=observed(r,[['storm'],['rain','storm'],[]])
        np.testing.assert_equal(x['raw'][:,:,0],[[2,7,0],[0,7,0]])
        self.assertTrue(np.isfinite(x['reading']).all())

    def test_causal_increment(self):
        m,n,w,g=71,9,3,4
        p=np.full((3,m+n,2),.5)
        t=np.arange(m+n)
        z=dict(ids=t,times=10*t,end=10*t+8,p=p,y=(t%2).astype(int))
        a,b=np.arange(m),np.arange(m,m+n)
        v=np.ones((m+n,w),int)*50
        x=np.zeros((m+n,g,w),int);x[:,:,0]=np.arange(m+n)[:,None]%2
        x[m:,:,0]=1
        x[:,1,:]=0
        d=dict(volume=v,raw=x,documents=v,reading=measure(x,v[:,None,:]),at=v)
        def calculate():
            before=select(z,a);after=select(z,b)
            return read_signal(before,after,sliced(d,a),sliced(d,b))
        ref=calculate();q=ref['shift']
        self.assertEqual(q.shape,(n,g,2))
        self.assertTrue(np.all(q[:,0,1]>0))
        self.assertTrue(np.all(q[:,1]==0))
        self.assertFalse(np.any(ref['hit'][:,1]))
        self.assertLessEqual(abs(q).max(),MAXIMUM+1e-8)
        z['y'][b]=1-z['y'][b]
        d['reading'][-1,0]=100.
        np.testing.assert_equal(calculate()['shift'][:-1],q[:-1])
        z['end'][m-1]=z['times'][m]
        with self.assertRaises(AssertionError):calculate()


if __name__=='__main__':unittest.main()

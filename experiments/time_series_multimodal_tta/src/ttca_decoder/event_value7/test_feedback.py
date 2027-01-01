import unittest
from value_credit import np,STEPS,targets,DEFAULT,optimize,plan
from value_second import independent,receive,compose,choices
from value_syllabus import signals
from value_debate import learned


class TestFeedback(unittest.TestCase):
    def setUp(self):
        p=np.array([[[.8,.2],[.2,.8]],[[.7,.3],[.1,.9]]])
        self.q=np.array([[[.2,.8],[.8,.2],[.0,.0]],[[.8,.2],[.2,.8],[.0,.0]]])
        self.mask=self.q.sum(-1)>0.
        self.z=dict(p=p,off=np.zeros_like(p),slope=np.full_like(p,1./64),pred=p.argmax(-1))
        self.y=np.array([1,0])

    def test_credit(self):
        b=self.q.copy()
        b[:,0]=b[:,1]
        for rule in ('joint','decision','hard','proper','literal'):
            g=targets(self.z,self.y,self.q,b,self.mask,rule,'raw')
            self.assertEqual(g.shape,(2,3,len(STEPS)))
            self.assertTrue((g[...,0]==0.).all())
            self.assertTrue((g[~self.mask]==0.).all())
        for method in ('log','uniform','raw'):
            g=targets(self.z,self.y,self.q,b,self.mask,DEFAULT,method)
            self.assertTrue((g[:,0,-1]>0.).all())
            np.testing.assert_array_equal(optimize(g,g,1.)[0],np.zeros_like(self.mask))
            self.assertTrue((optimize(-np.abs(g),g,0.)[0]==0.).all())

    def test_receipt_ignorance(self):
        def reply(x):
            m=np.full(self.mask.shape,'search')
            c=dict(current=x,v=dict(blind=x*.5),a=dict(status=m,doc=m,actual=m,passage=m),ok=self.mask)
            return receive(c,np.array([0,1]),np.array([True,False]))
        actual=reply(self.q)
        v=self.q.copy()
        v[0,1]=[1.,0.]
        v[1,1]=[1.,0.]
        for k in actual:np.testing.assert_array_equal(actual[k],reply(v)[k])
        self.assertEqual(actual['doc'][1],'')
        self.assertFalse(actual['valid'][1])

    def test_duplicates(self):
        c=np.array(['same','not','other','other'])
        k=np.array(['other','same','other','other'])
        a=np.ones((4,2));b=np.zeros_like(a);b[2]=a[2]
        r=independent('same',c,k,'same',c,np.ones(4,bool),a,b)
        np.testing.assert_array_equal(r,[0,0,0,1])

    def test_keep(self):
        z=self.z
        empty=np.zeros(2,bool)
        d=dict(x=np.zeros((2,2)),sent=empty,tried=empty,seen=empty)
        for mode in ('both','confirmed','rollback'):
            info=dict(rate=np.zeros(2),verify=empty,novel=empty)
            d['valid']=empty
            actual=compose(z,d,d,info,np.array([1,1]),np.array([1,1]),np.zeros(2),mode)
            np.testing.assert_array_equal(actual['p'],z['p'])
            np.testing.assert_array_equal(actual['pred'],z['pred'])

    def test_held_direction(self):
        x=['violent' if k%2 else 'quiet'for k in range(40)]
        d=np.array([[1.,-1.],[-1.,1.]]*10)
        i,j=np.arange(20),np.arange(20,40)
        r=list(signals(x,i,j,d,d))
        self.assertIn('violent',r[1][1])
        self.assertIn('quiet',r[1][2])
        self.assertEqual(list(signals(x,i,j,d,-d))[1][1],[])


if __name__=='__main__':unittest.main()

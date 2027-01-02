import unittest
from unittest.mock import patch
from value_localread import (np,ORDERS,context,consensus,choose,BOTH,match,decide,purchased,TWO,
        SINGLE,TOP,USABLE,TOTAL,AUTO_ONLY,RAW,WITHIN,UNIFORM,ONLY,ASSIGNED,FORCE,MUST,SAME,
        WAVE,OPEN,SECONDARY,ONE,AGREED,run_one,pack,REDACT,ALWAYS)


def history():
    p=np.array([[.3,.5,.2],[.21,.19,.60],[.2,.42,.38],[.09,.4,.51]])
    return dict(p=np.stack([p]*3),pred=np.stack([p.argmax(1)]*3),ids=np.arange(4),
        times=np.arange(4)+8,slope=np.ones((3,len(p),3)),off=np.zeros((3,len(p),3)))


def proposal():
    raw=[dict(service=s,metric=x,unit=j,wave=WAVE,j=i)
         for i,(s,x,j)in enumerate([('a',0,2),('a',0,1),('b',0,2),('b',1,2)])]
    return dict(terms=raw,slots=[dict(arm=BOTH,a=0,b=1,options=[1]),dict(arm=BOTH,a=2,b=1,options=[3])])


class TestLocalInquiry(unittest.TestCase):
    def test_order_disagreement(self):
        self.assertEqual(consensus([2,2]),2)
        self.assertEqual(consensus([2,3]),-1)
        self.assertEqual(consensus([-1,3]),-1)
        self.assertEqual(consensus([-1,-1]),-1)

    def test_paid_only(self):
        z=history();d=proposal()
        expected=np.zeros((4,4),bool);expected[0,1]=expected[2,3]=True
        np.testing.assert_equal(context(z,d)[BOTH],expected)
        price=np.array([[1.,2.,3.,4.],[0.,2.,3.,1.],[1.,1.,1.,0.],[1.,1.,1.,0.]])
        h={k:price for k in (TWO,UNIFORM,ONLY,RAW,FORCE)}
        with patch('value_localmenu.pricing',return_value=h):
            r=decide('a',z,d)
        np.testing.assert_equal(r[BOTH],[1,-1,-1,-1])
        np.testing.assert_equal(r[WITHIN],[1,-1,-1,-1])
        np.testing.assert_equal(r[SAME],[3,-1,-1,-1])
        np.testing.assert_equal(r[OPEN],[3,2,0,0])
        np.testing.assert_equal(r[FORCE],[1,-1,3,-1])
        np.testing.assert_equal(r[MUST],[1,2,3,0])
        for k in ASSIGNED:self.assertEqual(r[k].shape,(4,))

    def test_future_has_no_effect(self):
        z=history();d=proposal()
        empty=np.zeros((4,4));full=np.ones((4,4))
        h={k:full for k in (TWO,UNIFORM,ONLY,RAW,FORCE)}
        with patch('value_localmenu.pricing',return_value=h):
            before=decide('a',z,d)
            z['pred'][:,2:]=0
            z['p'][:,2:]=[.8,.1,.1]
            after=decide('a',z,d)
        for k in ASSIGNED:np.testing.assert_equal(before[k][:2],after[k][:2])

    def test_authorization(self):
        a=dict(x=np.arange(8.,dtype=float).reshape(2,2,2),span=np.ones((2,2,2),int),
             when=np.array([[1,1],[2,2]]),evidence=np.array([[1,2],[3,4]]))
        r=[dict(members=[0,1],metric=k,unit=k)for k in range(2)]
        ok=np.eye(2,dtype=bool)
        u=purchased(a,np.arange(2),r,ok)
        np.testing.assert_equal(u['known'],np.eye(2,dtype=int)*2)
        np.testing.assert_equal(u['latest'],np.diag([1,2]))
        np.testing.assert_equal(u['value'][ok],[[1,0,-2],[6,7,2]])
        self.assertTrue(np.isnan(u['value'][~ok]).all())
        a['x'][0,:,1]=1.e5
        np.testing.assert_equal(u['value'],purchased(a,np.arange(2),r,ok)['value'])

    def test_mask_and_no_order(self):
        z=history()
        d={BOTH:np.array([0,0,-1,-1]),'available':np.ones(4,bool)}
        h=pack(4,1,3)
        h['shift'][TWO][0,0]=[.6,-.6,0.]
        for k in ('known','seen','bill','latest'):h[k][0,0]=1
        h['valid'][TWO][0,0]=True;h['a'][TWO][0]=[1.,1.]
        for key in (BOTH,REDACT,ALWAYS):
            a,c,_=run_one('x',z,d,h,key,h)
            self.assertEqual((c['paid'],c['completed'],c['failed']),(2,1,1))
            np.testing.assert_equal(a['p'][:,1:],z['p'][:,1:])
            self.assertEqual(c['modified'],int(key!=REDACT))
            if key==REDACT:np.testing.assert_equal(a['p'],z['p'])

    def test_force_when_price_is_nonpositive(self):
        a=np.zeros((2,3));ok=np.array([[False,True,True],[False,False,False]])
        np.testing.assert_equal(choose(a,ok),[-1,-1])
        np.testing.assert_equal(choose(a,ok,a-np.inf),[1,-1])

if __name__=='__main__':unittest.main()

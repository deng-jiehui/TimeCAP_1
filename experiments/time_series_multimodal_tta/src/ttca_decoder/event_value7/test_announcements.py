"""Test release pairing, equal budgets and omission of forecast facts."""
from value_protected import combine
from value_vintages import shift,LEAD,DAY
from value_changes import execute,complete,np,SEEDS
from value_updates import lag
from value_clauses import timed
from value_mosaic import contents
import unittest


def article(clock,issue,values):
    spans=[]
    for k,slot,measurement in values:
        spans.append(dict(end=clock+3600*slot,field=k,token=str(measurement)))
    receipt=clock-issue*3600
    return dict(region='site',ts=receipt,issued=receipt-1800,issuer='agency',spans=spans)


class NewsTest(unittest.TestCase):
    def test_validity(self):
        clock=6*DAY
        new=article(clock,2,[('TEMP',0,71),('TEMP',24,22),('POP 12HR',12,40),
                    ('POP 12HR',24,10),('POP 12HR',36,80)])
        old=article(clock,15,[('TEMP',3,44),('POP 12HR',24,80)])
        a,b,dx=shift(new,old,clock)
        self.assertEqual(dx,{('POP 12HR',24):-70.})
        self.assertIn(('TEMP',0),a)
        self.assertNotIn(('TEMP',24),a)
        self.assertNotIn(('POP 12HR',36),a)
        self.assertNotIn(('TEMP',0),b)
        old['region']='wrong'
        with self.assertRaises(AssertionError):shift(new,old,clock)
        with self.assertRaises(AssertionError):shift(new,article(clock,2,[]),clock)
        with self.assertRaises(AssertionError):shift(article(clock,-2,[]),None,clock)

    def test_claim_and_period(self):
        self.assertEqual(combine('monthly distribution','monthly growth of employment'),
                         'monthly distribution growth of employment')
        self.assertEqual(combine('','generic request'),'generic request')
        self.assertEqual(timed('public notice'),'')
        text=timed('02-11 00:00 to 02-11 12:00: clouds expected')
        self.assertIn('v0clouds',text)
        self.assertNotIn('v2clouds',text)

    def test_ground_reference(self):
        self.assertEqual(contents(0,b'0.01 0 0 -0.01 -126 50','wld',None),'ok')
        with self.assertRaises(AssertionError):contents(0,b'0.01 0 0 0.01 -126 50','wld',None)

    def test_lag(self):
        stamps=np.asarray([1,1,2,4])
        ix=np.searchsorted(stamps,stamps,side='left')-1
        x=stamps[:,None].astype(float)
        old,now=lag(x,stamps,ix)
        np.testing.assert_array_equal(now,[0,0,1,2])
        valid,active=complete(np.stack([old,x],1))
        np.testing.assert_array_equal(valid,[0,0,1,1])
        np.testing.assert_array_equal(active,valid)

    def test_retention(self):
        shape=(len(SEEDS),5)
        p=np.broadcast_to([.65,.35],(*shape,2))
        z=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p))
        x=dict(observed=np.ones(5,bool),active=np.array([True,True,True,False,True]),
                    surprise=np.tile([-2.,2.],(5,1)))
        x['surprise'][-1]=0.
        out=execute(z,{'stream':x},['','missing','stream','stream','stream'],'surprise')
        self.assertTrue((out['request'][:,1]>=0).all())
        self.assertTrue((out['request'][:,0]<0).all())
        self.assertTrue((out['pred'][:,2]==1).all())
        self.assertTrue(np.all(out['p'][:,[0,1,3,4]]==p[:,[0,1,3,4]]))
        self.assertTrue(np.max(out['p'][:,:,1]/out['p'][:,:,0])<=3*.35/.65+1.e-8)


if __name__=='__main__':unittest.main()

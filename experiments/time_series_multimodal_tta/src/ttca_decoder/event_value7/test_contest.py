"""Minimal policy checks, spanning redemption, wrong page, health timing, and stop at either decision."""
import unittest
from unittest.mock import patch
from value_appear import focus,recognize,usable,np
from value_gambit import agenda,gains,result,override
from value_nearby import summaries,decode,live
from value_contest import arrays
from value_contrast import condition


class Contest(unittest.TestCase):
    def test_class_complement(self):
        p=np.asarray([[[.2,.1,.7]],[[.15,.15,.7]]])
        shift=np.array([[.4,-.2,.05]])
        direct=condition(p,shift)
        constrained=condition(p,focus(shift,p,1))
        np.testing.assert_allclose(constrained[...,1],direct[...,1])
        np.testing.assert_allclose(constrained[...,2]/constrained[...,0],p[...,2]/p[...,0])
        np.testing.assert_array_equal(focus(shift*0.,p,0),np.zeros_like(p))

    def test_negative_gain(self):
        p=np.array([[[.9,.1],[.2,.8]]])
        x=np.array([[[[-.25,.25],[0.,0.]],[[.25,-.25],[0.,0.]]]])
        score=gains(p,np.array([0,1]),x)
        self.assertTrue(np.all(score[:,0,1:]<0.))
        np.testing.assert_array_equal(score[:,1],0.)
        np.testing.assert_array_equal(score[...,0],0.)

    def test_pre_post(self):
        z=dict(pred=np.array([[1,1]]),p=np.array([[[.45,.55],[.4,.6]]]),off=0.,slope=1.)
        a=dict(status=np.full((2,2),'search'),doc=np.full((2,2),'article'),allowed=np.ones((2,2),bool))
        defs=[dict(mode=k,goal=0,arm=k+'_0')for k in ('ask','automatic')]
        values=np.array([[[0.,-.2,-.8],[0.,-.1,-.3]],[[0.,.2,.4],[0.,.1,.2]]])
        doc=dict(pre=values,defs=defs,z=z,a=a,post=-values,signal=np.array([[[[1.,-1.]]*2]*2]))
        j,ask=agenda(doc,'open')
        np.testing.assert_array_equal(ask,[False,True])
        np.testing.assert_array_equal(j,[1,0])
        a['allowed'][:]=False
        np.testing.assert_array_equal(agenda(doc,'open')[0],j)
        a['allowed'][:]=True
        hand=override(doc,j,'automatic')
        np.testing.assert_array_equal(hand,[1,1])
        kept=result(doc,j,ask)
        np.testing.assert_array_equal(kept['p'],z['p'])
        np.testing.assert_array_equal(kept['request'],[[-1,0]])
        changed=result(doc,j,ask,'always')
        np.testing.assert_array_equal(changed['p'][0,0],z['p'][0,0])
        self.assertEqual(changed['pred'][0,1],0)

    def test_observation_clock(self):
        ticks=[800,11600]
        info={800:'prior',11600:'present'}
        with patch('value_nearby.station',return_value=(ticks,info,'link')):
            self.assertIsNone(live('x',13400))
            self.assertEqual(live('x',13401)[:4],(11600,'present',800,'prior'))
            self.assertIsNone(live('x',18801))

    def test_rain_trace(self):
        sample=dict(p01i='T',tmpf='M',dwpf='M',wxcodes='-RA',skyc1='M',sknt='3.',mslp='M',vsby='M')
        data=summaries([decode(sample)])
        self.assertEqual(data[1],1.)
        self.assertTrue(np.isnan(data[3]))
        self.assertEqual(data[5],1.)
        self.assertTrue(np.isnan(data[7]))

    def test_same_issue_wrong_paragraph(self):
        z=dict(p=np.asarray([[[.3,.7]]]),times=np.array([15]))
        table=dict(doc=np.array([['x','x']]),passage=np.array([['a','b']]),time=np.array([[5,5]]))
        facts={'key':dict(kind='test',time=5,key='x',passage='a')}
        score=np.asarray([[1.,0.]])
        trained={'test':dict(i=[0],observed=[True],ref=['key'],when=[5],
                               level=score,residual=score,contrast=score)}
        receipt=recognize(z,table,trained,facts)
        self.assertEqual(receipt['actual'][0,0],'test')
        self.assertEqual(receipt['actual'][0,1],'')
        np.testing.assert_array_equal(receipt['level'][0,1],0.)


if __name__=='__main__':unittest.main()

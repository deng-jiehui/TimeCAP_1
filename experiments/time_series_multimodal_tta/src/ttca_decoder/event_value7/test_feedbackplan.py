import unittest
from unittest.mock import patch
from value_feedbackplan import (np,feedback,ORDERS,FIRST,SECOND,THIRD,UNIFORM,TWO,
        HIDDEN,MOVED,PAID,parse,display_order,card,best,PREVIOUS,OUTSIDE,resolve)


class TestRevision(unittest.TestCase):
    def test_only_two_periods(self):
        z=dict(p=np.ones((3,6,2))*.5)
        x=np.arange(18,dtype=float).reshape(6,3)
        v=dict(index=np.arange(6),step=np.repeat([FIRST,SECOND,THIRD],2),all_brier=x,
               joint_brier=x+1,all_net=x,joint_net=x-1)
        h=feedback(z,v,1,0,TWO)
        np.testing.assert_allclose(h[:,:,0],1000.)
        np.testing.assert_allclose(h[:,:,1],-2.)
        ref=feedback(z,v,1,0,UNIFORM)
        x[-2:]=np.nan
        np.testing.assert_equal(feedback(z,v,1,0,TWO),h)
        np.testing.assert_equal(feedback(z,v,1,0,UNIFORM),ref)

    def test_hidden_and_displaced(self):
        r={'t':'one','service':'two','slot':8}
        d={i:f'source{i}'for i in range(4)}
        a={i:np.full((2,2),float(i))for i in d}
        with patch('value_feedbackplan.options',return_value=(d,a)):
            raw=[card(r,PAID,side).splitlines()for side in ORDERS]
            self.assertEqual(raw[0],raw[1][::-1])
            alt=card(r,MOVED,ORDERS[0]).splitlines()
            hide=card(r,HIDDEN,ORDERS[0]).splitlines()
            self.assertEqual([s.split()[0]for s in raw[0]],hide)
            self.assertEqual([s.split()[0]for s in alt],hide)
            credits=lambda x:sorted(s.split()[-1]for s in x)
            self.assertEqual(credits(alt),credits(raw[0]))
            self.assertTrue(all(u!=v for u,v in zip(raw[0],alt)))

    def test_grammar(self):
        self.assertEqual(parse('Stop.'),('stop',''))
        self.assertEqual(parse('KEEP')[0],PREVIOUS)
        self.assertEqual(parse('A | B')[0],'invalid')
        self.assertEqual(parse('NEW upstream Doppler radar')[0],OUTSIDE)
        self.assertEqual(parse('XYX')[0],'invalid')
        self.assertEqual(parse('XYX',['XYX']),('ok','XYX'))

    def test_codes_and_keep(self):
        r=dict(t='Q',service='P',answer=0,terms='some text')
        items=[dict(id=i,unit=2,metric=i,subject='XYY')for i in range(2)]
        with patch('value_feedbackplan.memory',return_value=(dict(terms=items),{})),\
             patch('value_feedbackplan.handles',return_value=({},{2:'XYY index'})):
            self.assertEqual(resolve(r,'keep',None,1)[2],1)
            self.assertEqual(resolve(r,'XYY',None,1)[2],1)
            self.assertEqual(resolve(r,'STOP',None,1)[2],-1)
            self.assertEqual(resolve(r,'NEW sector holdings filings',None,1)[2],-1)

    def test_disagree(self):
        d={0:np.array([[2.,1.],[-1.,1.]]),1:np.array([[-2.,0.],[9.,2.]])}
        self.assertEqual(best(d,True),-1)
        self.assertEqual(best(d,False),0)
        d[2]=np.array([[.3,2.],[.2,0.]])
        self.assertEqual(best(d,True),2)


if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from value_clueteach import (intro,ACTUAL,CONCEAL,PLACEBO,INDEPENDENT,transfer,shuffle,stratum)
from value_cluecredit import joint,MAXIMUM,marginal


class Feedback(unittest.TestCase):
    def row(self,i):
        return dict(id=str(i),state='meter',active=[True]*5,conflict=False,
                    request='outside news '+str(i),quantity='record '+str(i),
                    delivery='ok',reading='directional',passage='dated text',
                    reply_gain=[0.,0.,.04*i,0.,.03*i],reply_net=[0.]*5,writer=.04*i,meter=0.)

    def test_conserve_loss_and_include_disagreement(self):
        c=np.array([-.2,.3,.15])
        w,m=marginal(np.array([.15,.25,.10]),np.array([.0,.1,.15]),c)
        np.testing.assert_allclose(w+m,c)
        x,y=marginal(.3,.4,0.)
        self.assertAlmostEqual(x,-y)
        self.assertLess(x,0.)

    def test_cancel_when_contradictory(self):
        u=np.array([[.3,-.3],[.5,-.5],[0.,0.],[0.,0.]])
        v=np.array([[-.1,.1],[.5,-.5],[.1,-.1],[0.,0.]])
        q,clash=joint(np.zeros(4,int),np.ones(4,int),u,v)
        np.testing.assert_equal(clash,[True,False,False,False])
        np.testing.assert_allclose(q,[[0.,0.],[MAXIMUM,-MAXIMUM],[.1,-.1],[0.,0.]])

    def test_shuffle_does_not_move_inputs(self):
        rows=[self.row(i+1)for i in range(4)]
        rows[-1]['state']='news'
        mapping=shuffle(rows,np.random.default_rng(2026))
        self.assertEqual(mapping[-1],3)
        for i,j in enumerate(mapping[:3]):
            a,b=rows[i],rows[j]
            c=transfer(a,b)
            self.assertNotEqual(a['writer'],c['writer'])
            self.assertEqual(stratum(c),stratum(a))
            self.assertEqual(intro([a],CONCEAL),intro([c],CONCEAL))
            self.assertNotEqual(intro([a],ACTUAL),intro([c],PLACEBO))
            self.assertEqual(intro([a],INDEPENDENT),[])
            self.assertEqual(intro([a],ACTUAL),intro([a],PLACEBO))
            self.assertEqual(a['request'],c['request'])
        with self.assertRaises(AssertionError):transfer(rows[0],rows[-1])


if __name__=='__main__':unittest.main()

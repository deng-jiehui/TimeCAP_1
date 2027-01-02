import unittest
from unittest.mock import patch
import numpy as np
import value_boundarywalk as walk
import value_boundaryterms as terms
import value_boundaryask as ask


class ForecastTargets(unittest.TestCase):
    def test_scalar_training_equivalent_to_one_input(self):
        rng=np.random.default_rng(34)
        n=75
        x=rng.normal(size=(n,4));x[:,-1]=0.
        c=np.column_stack([np.ones(n),rng.random(n)])
        p=np.column_stack([c[:,1],1.-c[:,1]])
        dates=np.arange(n)//3
        y=(x[:,0]+rng.normal(size=n)>0.).astype(int)
        q=c[-10:];v=x[-10:]
        z=walk.separate(c,x,p,y,dates,q,v)
        for j in range(x.shape[1]):
            trained=walk.fit(c,x[:,[j]],p,y,dates)
            row=walk.response(trained,q,v[:,[j]],2)
            np.testing.assert_allclose(z[:,j],row,atol=1.e-13)

    def test_tied_or_unseen_reading(self):
        x=np.array([[1.,0.],[2.,0.],[2.,0.]])
        a,b=walk.rank(x,np.array([[2.,2.],[3.,0.]]))
        np.testing.assert_array_equal(a[1],a[-1])
        np.testing.assert_array_equal(a[1],b[0])
        np.testing.assert_array_equal(b[:,1],np.zeros(2))
        self.assertGreater(b[1,0],b[0,0])

    def test_no_selection_and_missing_both_preserve(self):
        d={terms.COMBINED:np.zeros((1,2)),terms.INDEPENDENT:np.array([[[.2,-.2],[.1,-.1]]]),'ix':np.arange(2)}
        loc=(np.array([[0,0],[-1,-1]]),np.arange(2))
        with patch.object(terms,'locations',return_value=loc),patch.object(terms,'result',return_value=d):
            docs,cols,w=terms.assignments('t','s',0,np.array([[-1,1],[1,-1]]))
            np.testing.assert_array_equal(docs,[[-1,0],[-1,-1]])
            np.testing.assert_array_equal(cols,[[-1,1],[1,-1]])
            np.testing.assert_array_equal(w[docs<0],0.)
            np.testing.assert_array_equal(w[docs>=0],[[.1,-.1]])

    def test_fact_count_removes_duplicate_values(self):
        d=dict(kind=terms.VERTICAL,name='p',region='',title='a',unit='b')
        y=list(terms.styles(d))
        self.assertEqual(len(y),12)
        self.assertEqual(len(set(a['topic']for a in y)),12)
        self.assertEqual(len(list(terms.styles(dict(d,kind=terms.POINTS)))),20)

    def test_threshold_is_not_a_calendar_date(self):
        self.assertEqual(ask.decode('SPY one percent put vertical')['status'],ask.READY)
        self.assertEqual(ask.decode('SPY 1% put vertical')['status'],ask.READY)
        self.assertNotEqual(ask.decode('SPY price December 2021')['status'],ask.READY)
        self.assertNotEqual(ask.decode('SPY tomorrow\nSPY today')['status'],ask.READY)

    def test_second_writer_cannot_change_stop_or_skip(self):
        stop=ask.decode('STOP')
        self.assertEqual(ask.decode('ask again',stop)['status'],ask.IDLE)
        u=ask.decode('SPY ETF option ratio')
        self.assertEqual(ask.decode('STOP',u)['query'],u['query'])
        self.assertEqual(ask.decode('KEEP',u)['query'],u['query'])
        self.assertEqual(ask.decode('SPY public trades',u)['query'],'SPY public trades')

    def test_feedback_mask_and_reversal(self):
        x=[dict(fact='reading',net=1.,n=5,gain=.4,a=.21,b=.19)]
        self.assertIn('+0.21',ask.evidence(x,ask.FACTUAL)[0])
        self.assertNotIn('0.21',ask.evidence(x,ask.HIDDEN)[0])
        self.assertIn('-0.21',ask.evidence(x,ask.BACKWARD)[0])


if __name__=='__main__':unittest.main()

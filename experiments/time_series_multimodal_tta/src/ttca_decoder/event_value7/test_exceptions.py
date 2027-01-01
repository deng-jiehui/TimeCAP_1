"""No temporal lookahead. Every effective change must have an actual paid proof."""
from value_findings import split_score,increments,penalty,assignments
from value_predicates import terms,NUMERIC,LEXICAL,PLANNED,pack
from value_words import normalize
from value_exceptions import priced,act,choice,np
from value_dates import monthly,TOPICS
from value_almanac import response,JAPAN,NAO
from value_transfer import cdf,agree,contrast
import unittest


class Events(unittest.TestCase):
    def test_monthly(self):
        valid=' '.join(str(x)for x in range(1,13))
        with self.assertRaises(AssertionError):
            monthly(2021,TOPICS[0],TOPICS[0]+' (previous) '+valid+' Labor')
        self.assertEqual(len(monthly(2021,TOPICS[0],TOPICS[0]+' (previous) '+' '.join(
           str(np.busday_offset(str(2021)+'-'+format(i,'02d')+'-01',0,roll='forward'))[-2:]
           for i in range(1,13))+' Labor')[0]),12)

    def test_schedule_cannot_look_ahead(self):
        z=dict(times=[1620000000],start=[1620000000],end=[1620075600])
        issue=dict(year=2021,first=1600000000,issuer=NAO,topic=JAPAN,dates=['2021-05-03'])
        self.assertEqual(response(z,0,issue),1)
        with self.assertRaises(AssertionError):response(z,0,dict(issue,first=z['times'][0]))

    def test_exact_term(self):
        self.assertIn('storm motion',terms('Storm motion east'))
        self.assertNotIn('storm motion',terms('Storm during motion east'))
        self.assertNotIn('sunday',terms('Sunday'))
        self.assertNotIn('2026',terms('2026'))

    def test_bounds(self):
        rule=[NUMERIC,'official','source','count','>=',1.]
        self.assertEqual(normalize('check >= 1 event',rule),('search','check at least 1 event'))
        for bad in ['check <= 1 event','check >= 1.4 event','new >= 1 | event','win >= 1\\nnow','ABC >= 10']:
            self.assertEqual(normalize(bad,rule)[0],'invalid')

    def test_no_extra_clock(self):
        numeric=(NUMERIC,'issue','source','count')
        dates=(PLANNED,'calendar','agency','index')
        text=(LEXICAL,'news','','drought')
        rules=[[*numeric,'>=',1.],[*dates,'applies',0.],[*text,'contains',0.]]
        result=pack(dict(ids=range(3)),rules,({numeric:[(0,1.),(1,.8)]},{text:[2]},{dates:[1]}))
        np.testing.assert_array_equal(np.unpackbits(result,axis=0,count=3),np.eye(3))

    def test_split_and_penalty(self):
        self.assertTrue(np.isneginf(split_score(np.array([-1.]),np.array([5.]))[0]))
        self.assertTrue(np.isneginf(split_score(np.array([8.]),np.array([0.]))[0]))
        self.assertEqual(split_score(np.array([2.]),np.array([3.]))[0],5.)
        w=np.exp(-penalty([[LEXICAL],[NUMERIC],[LEXICAL]]))
        np.testing.assert_allclose(w,[.25,.5,.25])
        p=np.array([[.7,.3]])
        gain=increments(p,np.array([1]),False)
        self.assertTrue(gain[0,-1]>0 and gain[0,0]<0)

    def test_query_before_result(self):
        p=np.tile([.65,.35],(3,3,1))
        z=dict(p=p,pred=p.argmax(-1),ids=np.arange(3),times=np.arange(3),off=p*0.,slope=p*0.+1.)
        ctx=dict(z=z,cols=np.arange(2),shift=np.array([[0.,1.],[0.,.1]]),prob=np.array([.1,.9]))
        i,q=choice(ctx)
        self.assertTrue(q.all() and not i.any())
        r=act(ctx,np.array([[0,1],[1,0],[0,0]],bool))
        np.testing.assert_array_equal(r['pred'][0],[0,1,0])
        np.testing.assert_array_equal(r['request'][0],[0,0,0])
        np.testing.assert_array_equal(r['p'][:,[0,2]],p[:,[0,2]])

    def test_ranking_does_not_use_future(self):
        x=np.arange(80)[:,None].astype(float)
        a=cdf(x,np.array([[60.]]))[0]
        b=cdf(x,np.array([[60.],[1.],[1.e8]]))[0]
        np.testing.assert_array_equal(a,b[:len(a)])
        d=contrast(np.ones((80,1)),np.ones((1,1)),x,np.array([[np.nan]]),np.ones(80))
        self.assertTrue(all(v[-1,0]==0 for v in d))
        np.testing.assert_array_equal(agree(np.array([[1.,-1.]]),np.array([[-.5,1.]])),[[0.,0.]])


if __name__=='__main__':unittest.main()

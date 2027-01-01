"""Test interventions, exact fallback, and marginal price using invented inputs only."""
import unittest
from value_linecredit import (np,FIRM,ALLREAD,NOVEL,DIFFERENCE,NOHOLD,LEARN,
    fit,report,dispatch,select,voice,adjust,possible,MAXIMUM,direction,take,value_,counter)
from value_addresscue import interpret,literal,CODES,SYMBOL
from value_telegraph import eligible,remaining
from value_linebatch import envelope
from value_assimilate import posterior


def prior(n):
    p=np.broadcast_to(np.array([.6,.4]),(3,n,2)).copy()
    state=dict(p=p,slope=np.ones_like(p),off=np.zeros_like(p))
    return state|dict(pred=posterior(state,p))


class Assignment(unittest.TestCase):
    def test_explicit(self):
        codes=['taf','taf/KSFO','taf/KOAK','discussion']
        self.assertEqual(literal('SFO TAF rain',codes),'taf/KSFO')
        self.assertEqual(literal('OAK TAF rain',codes),'taf/KOAK')
        self.assertEqual(literal('OAK SFO TAF rain',codes),'taf')
        self.assertEqual(literal('SFO rain',codes),CODES)
        self.assertEqual(literal('taf discussion',codes),CODES)

    def test_no_forged_sources(self):
        codes=['taf','taf/KSFO','taf/KOAK','discussion']
        self.assertEqual(interpret('STOP',codes)['status'],'stop')
        self.assertEqual(interpret('[TAF/KOAK] | OAK wind',codes)['source'],'taf/KOAK')
        self.assertEqual(interpret('ANY | question rain showers',codes)['words'][0],'rain')
        for text in ('bogus | thunderstorms','taf | STOP','taf |','news | up | down','taf | high\nwinds'):
            self.assertEqual(interpret(text,codes)['status'],'invalid')
        db=dict(channel=np.array(['taf','taf','discussion']),publisher=np.array(['KSFO','KOAK','KSFO']))
        np.testing.assert_array_equal(eligible(np.arange(3),'taf/KSFO',db),[0])
        np.testing.assert_array_equal(eligible(np.arange(3),'taf',db),[0,1])

    def test_limits_part_of_cache_key(self):
        first=dict(words=['rain','wind'],status=SYMBOL)
        reuse=first|dict(words=['wind','rain','wind'])
        bound=first|dict(source='test')
        proposed,keys=remaining([first],[reuse,bound,reuse,bound])
        self.assertEqual(proposed,[bound])
        self.assertEqual(keys,[0,1,0,1])

    def test_counter(self):
        def q(topic,arm,s=SYMBOL):return dict(topic=topic,arm=arm,status=s)
        rows=[q('a','w'),q('a','x'),q('b','w'),q('b','x','stop')]
        np.testing.assert_array_equal(counter(rows,np.array([0,2,-1]),'x'),[1,-1,-1])


class Marginal(unittest.TestCase):
    def test_no_prize_for_bias(self):
        rng=np.random.default_rng(2022)
        p=rng.dirichlet([2,3,4],size=125)
        y=np.zeros(len(p),int)
        x=np.broadcast_to(np.array([.2,-.1,-.1]),(len(p),3,3))
        np.testing.assert_array_equal(fit(p,y,x),[0.,0.,0.])

    def test_polarity(self):
        y=np.tile([0,1],85);p=prior(len(y))['p'][0]
        x=(np.eye(2)[y]-.5)[:,None,:]
        self.assertGreater(fit(p,y,x)[0],0.)
        self.assertEqual(fit(p,y,-x)[0],0.)
        delta=adjust(x,np.ones(1)*20)
        self.assertLessEqual(abs(delta).max(),MAXIMUM)
        np.testing.assert_array_equal(direction(p,delta)[:,0],1-2*y)

    def test_existing_fact(self):
        p=np.array([[[.1,.8,.1],[.2,.2,.6],[.3,.6,.1]]])
        m=np.array([[[.1,.8,.1],[.7,.2,.1],[.2,.1,.7]]])
        np.testing.assert_array_equal(report(p,m,NOVEL)[0,:2],0.)
        np.testing.assert_array_equal(report(p,m,DIFFERENCE)[0,:2],0.)
        self.assertGreater(report(p,m,NOVEL)[0,2,1],0.)
        self.assertLessEqual(report(p,m,DIFFERENCE)[0,2,1],report(p,m,FIRM)[0,2,1])

    def test_keep_and_missing_exact(self):
        z=prior(5)
        q=np.array([0,0,0,-1,0])
        a=np.array([[.7,.2,.1],[.1,.7,.2],[.1,.8,.1],[.1,.7,.2],[.1,.1,.8]])
        x=voice(a[:,None,:],True)
        ok=np.array([1,1,0,1,1],bool)[:,None]
        h=dict(beta=np.array([1.]),allow=np.array([[False],[True]]))
        full=dispatch(z,q,x,ok,h,NOHOLD)
        safe=dispatch(z,q,x,ok,h,LEARN)
        np.testing.assert_array_equal(safe['p'][:,1:],z['p'][:,1:])
        self.assertTrue((full['step'][:,1]>0.).all())
        np.testing.assert_array_equal(full['p'][:,2:],z['p'][:,2:])
        self.assertEqual(int(safe['observed'][0].sum()),3)
        self.assertEqual(int(safe['asked'][0].sum()),4)
        np.testing.assert_array_equal(take(ok,q),[True,True,False,False,True])
        self.assertTrue(possible(z).all())

    def test_actual_credit(self):
        z=prior(2);idx=np.array([0,1]);truth=np.array([1,0])
        d=np.broadcast_to(np.array([-.4,.4]),(2,1,2))
        profit,net=value_(z,idx,d,truth)
        np.testing.assert_array_equal(net[:,0],[1,-1])
        self.assertGreater(profit[0,0],0.)
        self.assertLess(profit[1,0],0.)

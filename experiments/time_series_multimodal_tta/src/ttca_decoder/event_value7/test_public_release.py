"""Independent issue counting and per-query fallbacks. No private examples required."""
from value_rank import increment,change
from value_unique import train_once
from value_witness import units
from value_stop import decision
from value_data import np,SEED
import unittest


class Mechanisms(unittest.TestCase):
    def sample(self):
        rng=np.random.default_rng(SEED)
        p=rng.dirichlet([1.,2.,1.],size=40)
        observations=np.repeat(np.arange(20),2)
        signals=rng.normal(0,1,p.shape)
        yes=np.ones(40,bool)
        return p,observations,signals,yes

    def test_shift(self):
        p,obs,d,show=self.sample()
        before=increment(p,d,obs,show)
        self.assertTrue(np.any(before!=0))
        # A constant per-class logit adjustment cannot reorder pairs of forecasts.
        x=np.broadcast_to([.25,-.5,.125],p.shape)
        np.testing.assert_array_equal(increment(p,x,obs,show),np.zeros_like(p))
        np.testing.assert_allclose(increment(p,d+x,obs,show),before)

    def test_future(self):
        p,obs,d,show=self.sample()
        original=increment(p,d,obs,show)
        show[11:]=False
        d[11:]=1.e3
        dif=increment(p,d,obs,show)
        np.testing.assert_array_equal(original[:11],dif[:11])
        np.testing.assert_array_equal(dif[11:],0.)
        np.testing.assert_allclose(dif.sum(1),0.,atol=1.e-14)

    def test_duplicate(self):
        rows=[]
        for i in range(100):
            item=dict(quote='Future load (%) '+str(100*(i%2)),published=i//10,issuer='city',
                   article=str(i),source='projection')
            rows.append((str(i),100+i,102+i,np.array([.5,.5]),i%2,{'projection':item}))
        trial=train_once(rows)
        self.assertFalse(trial['best'])
        self.assertGreater(trial['rejected']['editions'],0)
        self.assertEqual(units([r[-1]['projection']for r in rows],[])[0].shape,(100,0))

    def test_ask(self):
        self.assertEqual(decision(' STOP.'),'stop')
        self.assertEqual(decision('Verify recent public reports'),'ask')
        self.assertEqual(decision('Verify'),'invalid')
        self.assertEqual(decision('Please search whatever is available'),'invalid')


if __name__=='__main__':unittest.main()

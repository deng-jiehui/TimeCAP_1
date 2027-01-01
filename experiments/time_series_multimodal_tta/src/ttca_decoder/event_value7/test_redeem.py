import unittest
from value_redeem import (np,shrink,repay,adjust,change,shorten,posterior,MAXIMUM,
                          softmax,quadratic)
from value_ratify import recover


class Contract(unittest.TestCase):
    def test_parser(self):
        b=[dict(issuer='press',field='one'),dict(issuer='data',field='two')]
        self.assertEqual(recover('press  :: one',b,[0,1]),('confirmed',0))
        self.assertEqual(recover('press  :: one',b,[1]),('invalid',-1))
        self.assertEqual(recover('one',b,[0]),('invalid',-1))
        self.assertEqual(recover('stop.',b,[0]),('stop',-1))

    def test_quadratic(self):
        rng=np.random.default_rng(2026)
        for k in (2,3):
            y=np.eye(k)[rng.integers(0,k,32)]
            p=rng.dirichlet(np.ones(k),size=(3,32))
            shift=rng.uniform(-MAXIMUM,MAXIMUM,size=(32,4,k))
            cost=quadratic({'p':p},shift)
            for c in range(k):
                q=softmax(np.log(p[:,:,None])+shift[None,:,:,c,None]*np.eye(k)[c],axis=-1)
                truth=y[:,None,:]
                def improvement(f):
                    a=p[:,:,None,:];b=a+f*(q-a)
                    return .5*(((a-truth)**2-(b-truth)**2).sum(-1)).mean(0)
                gain=improvement(1.)
                r=cost[:,:,c]
                np.testing.assert_allclose(repay(gain,r,.7),improvement(.7),atol=1.e-12)
                fraction=shrink(gain,r,np.ones_like(gain))
                for alpha in np.linspace(0,1,17):
                    self.assertTrue(np.all(improvement(fraction[:,None]).sum(0)+1.e-11>=improvement(alpha).sum(0)))
                self.assertTrue((shrink(gain,r,np.ones_like(gain)*.1)==0.).all())

    def test_reach(self):
        rng=np.random.default_rng(2024);n=83
        for k in (2,3):
            p=rng.dirichlet(np.ones(k),size=(3,n))
            z=dict(p=p,slope=rng.uniform(.001,1.,p.shape),off=rng.uniform(-.3,.3,p.shape))
            z['pred']=posterior(z,p)
            h=dict(k=k,fraction=rng.random((2*k,2)))
            a=rng.integers(-1,2*k,n)
            f=shorten(z,a,h)
            for d in np.linspace(-MAXIMUM,MAXIMUM,33):
                q=adjust(z,a,h,a>=0,np.full(n,d))
                np.testing.assert_array_equal(posterior(z,q)[:,f<0],z['pred'][:,f<0])
            s=rng.random((n,2))>.2
            data=dict(seen=s,ok=s,shift=rng.uniform(-MAXIMUM,MAXIMUM,(n,2,k)))
            new=change(z,a,h,data)
            cold=change(z,a,h,data,zero=True)
            np.testing.assert_array_equal(cold['p'],z['p'])
            np.testing.assert_array_equal(new['p'][~new['observed']],z['p'][~new['observed']])

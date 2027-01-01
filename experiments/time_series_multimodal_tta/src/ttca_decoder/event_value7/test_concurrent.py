"""A condition is useful only if it is available for the same active observation."""
import unittest
import numpy as np
import value_concurrent as c
import value_conditionalbid as q
import value_falsealarm as f
import value_passagebank as p


class Conditional(unittest.TestCase):
    def test_matching_slot(self):
        h=np.array([[.2,.7,.3,.1],[np.nan]*4])
        w=np.array([[1.,0.,2.,3.],[4.,6.,7.,2.]])[:,:,None]
        a,b=c.together(h,w,'maximum')
        wrong,_=c.together(h,w,'maximum',c.DECOY)
        self.assertEqual(a[0,0],0.)
        self.assertEqual(b[0,0],1.5)
        self.assertEqual(wrong[0,0],3.)
        self.assertTrue(np.isnan(a[1,0]))
        self.assertTrue(np.isnan(b[1,0]))
        e,_=c.together(h,w,'change')
        self.assertEqual(e[0,0],2.)

    def test_one_field_update(self):
        rng=np.random.default_rng(2026);n=120
        x=rng.normal(size=(n,1))
        y=(x[:,0]>0).astype(int)
        p0=np.tile([.4,.6],(n,1))
        np.testing.assert_allclose(c.fisher(p0,x,y),c.fit_step(p0,x,y))

    def test_no_lookahead(self):
        r=np.random.default_rng(2026);n=80
        p0=np.tile([.4,.6],(n,1));i=np.arange(64);j=np.arange(64,n)
        x=r.normal(size=n);a=r.normal(size=(n,2,2))
        a[66]=np.nan
        old,gate=c.design(p0[i],p0[j],x,a,i,j)
        a[67:]*=-1.e3
        new,flag=c.design(p0[i],p0[j],x,a,i,j)
        np.testing.assert_array_equal(old[:67],new[:67])
        y=(x[i]>0).astype(int)
        v,ok=c.read_pairs(p0[i],p0[j],y,old,gate,[0,1])
        w,_=c.read_pairs(p0[i],p0[j],y,new,flag,[0,1])
        np.testing.assert_array_equal(v[:3],w[:3])
        self.assertFalse(ok[2]);self.assertTrue((v[2]==0.).all())
        self.assertLessEqual(abs(v).max(),c.MAXIMUM+1.e-12)

    def test_no_fields(self):
        p0=np.tile([.25,.75],(21,1))
        x=np.zeros((21,0,3))
        shift,ok=c.read_pairs(p0[:11],p0[11:],np.ones(11,int),x,x.astype(bool),[])
        self.assertFalse(ok.any())
        self.assertTrue((shift==0.).all())

    def test_refusal(self):
        x=np.tile([.2,-.2],(3,1))
        z=dict(seen=np.array([True,True,False]),step=np.array([[.4,-.4],[-.2,.2],[.0,.0]]),
               worth=np.zeros(3,bool))
        np.testing.assert_array_equal(q.revise(x,z,q.EXECUTE),x)
        np.testing.assert_array_equal(q.revise(x,z,q.TIE),x*np.array([1.,0.,1.])[:,None])
        np.testing.assert_array_equal(q.revise(x,z,q.FILTER),x*np.array([1.,0.,0.])[:,None])

    def test_no_benefit_from_harm(self):
        n=q.ENOUGH
        state=dict(active=np.ones(n,bool),base_net=np.zeros(n),base_brier=np.ones(n),
                   joint_brier=np.full(n,2.),joint_net=np.zeros(n))
        self.assertTrue(q.improve(state))
        state['joint_net'][0]=-1
        self.assertFalse(q.improve(state))

    def test_column_list(self):
        terms={'ice','snow','liquid'}
        for x in ('ice:snow:liquid','ice,snow,liquid','ice snow liquid'):
            self.assertEqual(f.fields_only(x,terms),('search',['ice','snow','liquid']))
        for x in ('STOP','ice snow temp','frozen','ice:ice','ice:0.1','gold | other'):
            self.assertNotEqual(f.fields_only(x,terms)[0],'search')

    def test_offsets(self):
        for text in ['tiny','word '*1000,'x'*3000,'  \n\nHello. Numbers: 4.3... ZONE!\nRelated.','A'+' && B. '*76,'Hello! \r\n Before dawn. '*55]:
            parts=list(p.split(text))
            self.assertEqual(''.join(text[a:b]for a,b in parts),text)
            self.assertTrue(all(0<b-a<=p.CEILING for a,b in parts))
            self.assertEqual([b for a,b in parts[:-1]],[a for a,b in parts[1:]])

    def test_graph(self):
        rows=[('a','A line about likelihood. Another line.'),('b','!!!'),('c','Heavy rain.')]
        v=p.graph(rows)
        self.assertEqual(v['begin'][1],v['begin'][2])
        self.assertEqual(len(v['ptr']),len(v['owner'])+1)
        self.assertEqual(v['ptr'][-1],len(v['cols']))
        self.assertEqual(set(v['owner']),{0,2})


if __name__=='__main__':unittest.main()

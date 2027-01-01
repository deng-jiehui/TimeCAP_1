import unittest
import numpy as np
import value_pressupdate as u
import value_presspolicy as p
import value_pressorders as o
import value_pressreader as x


class CheckIntervention(unittest.TestCase):
    def test_rewriting_cannot_abstain_for_previous_question(self):
        chosen=u.parse('news on rain')
        for raw in ('STOP','time in 2020','', 'KEEP'):
            z=u.paraphrase(raw,chosen)
            self.assertEqual(z['status'],u.READY)
            self.assertEqual(chosen['query'],z['query'])
        self.assertEqual(u.paraphrase('words to use',u.parse('STOP'))['status'],u.IDLE)

    def test_advice_preserves_old_hits_and_cost(self):
        v=dict(found=15,loss=.3,net=2.,contrast=.1)
        d=dict(issued=17,multi=5,different=4,policy=v,automatic=v)
        q=dict(feedback=d,first=u.parse('earlier question'))
        positive,hidden,opposite=(u.explain(q,k)for k in u.PLANS)
        self.assertEqual(positive[:2],hidden[:2])
        self.assertEqual(positive[:2],opposite[:2])
        self.assertIn('found 15',positive[-1])
        self.assertIn('found 15',opposite[-1])
        self.assertIn('-0.3000',opposite[-1])
        self.assertNotIn('0.3',' '.join(hidden))

    def test_projected_probability_limits(self):
        self.assertEqual(p.coefficient([(0,0)]),0.)
        self.assertEqual(p.coefficient([(-1,.1)]),0.)
        self.assertEqual(p.coefficient([(3,2)]),1.)
        self.assertEqual(p.coefficient([(1,2),(-.3,1)]),.7/3)

    def test_not_a_hidden_update(self):
        q=np.array([[[.6,.4],[.25,.75],[.25,.75]]])
        step=np.array([[-.3,.3],[1.,-1.],[1.e-12,-1.e-12]])
        a=p.multiplier(q,step,[.5,0.])
        np.testing.assert_allclose(a,[.5,.5,.5])
        z=p.correct(q,step,np.array([0.,.5,.5]))
        np.testing.assert_array_equal(z[:,[0,2]],q[:,[0,2]])
        np.testing.assert_allclose(z[:,1],.5*(q+p.moved(q,step[None]))[:,1])

    def test_zero_column_is_not_last(self):
        d=p.passage(np.array([[.2,-.2]]),np.array([-1,0]))
        np.testing.assert_array_equal(d,[[0.,0.],[.2,-.2]])

    def test_benchmark_same_calendar_and_reader(self):
        rows=[dict(arm=k,section=j)for j in range(2)for k in o.AUTO+o.ATLAS+(o.POOL,)]
        order=np.zeros((3,len(rows)))
        order[0,0]=.2;order[0,3]=.3;order[1,16]=.4;order[1,19]=.2
        sets=o.sell(rows,np.array([True,True,True]),order,order)
        np.testing.assert_array_equal(sets[o.PORTFOLIO],[3,16,-1])
        np.testing.assert_array_equal(sets[o.MATCH],[0,16,-1])
        np.testing.assert_array_equal(sets[o.STANDARD],[0,16,-1])
        for k,j in sets.items():
            if o.SHARED in k:np.testing.assert_array_equal(j>=0,[True,True,False])

    def test_intention_includes_abstention(self):
        rows=[dict(arm=k,section=0)for k in o.AUTO+(o.FACT,o.FACT+o.CUE)]
        order=np.full((1,len(rows)),.8)
        ops=o.sell(rows,np.array([True]),order,order)
        self.assertEqual(ops['robot_common_taught'][0],-1)
        self.assertGreaterEqual(ops['robot_assigned_taught'][0],0)
        self.assertEqual(ops['robot_assigned_revised'][0],-1)

    def test_equal_doc_enforced(self):
        p0=dict(p=np.array([[[.3,.7]]]),pred=np.array([[1]]))
        meta=dict(section=[3],hit=[True],multi=[True],doc=np.array([11]))
        self.assertEqual(x.equality(p0,p0,meta,meta)['swaps'],0)
        with self.assertRaises(AssertionError):x.equality(p0,p0|dict(p=p0['p']*.5),meta,meta)

    def test_no_search_exact_fallback(self):
        z=dict(p=np.array([[[.52,.48]]]),pred=np.array([[0]]),off=0.,slope=1.)
        q=np.array([-1])
        meta,t,_,a,_=x.observed(z,q,{})
        row=x.deliver(z,q,meta,t,a)
        np.testing.assert_array_equal(z['p'],row['p'])
        self.assertFalse(row['observed'].any())
        self.assertFalse(row['asked'].any())


if __name__=='__main__':unittest.main()

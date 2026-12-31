"""Clock, fallback and pre-search invariants. No historical labels or model inference."""
from value_data import np,SEED
from value_experience import held,header
from value_schemas import regress,innovation,revision,periods,LIMIT,numeric
import unittest


class Chronology(unittest.TestCase):
    def test_common_clock(self):
        rows=[(i,i//3,i//3+2)for i in range(300)]
        a,b,c=periods(rows)
        assert not (a&b|b&c|a&c).any()
        for s,t in [(a,b),(b,c)]:
            end=max(row[2]for i,row in enumerate(rows)if s[i])
            start=min(row[1]for i,row in enumerate(rows)if t[i])
            self.assertLess(end,start)

    def test_future_feedback(self):
        g=np.random.default_rng(SEED)
        x=g.normal(size=200)
        y=(x>0).astype(int)
        p=np.full((200,2),.5)
        visible=np.arange(200)<120
        model=regress(p,y,x,visible)
        x[~visible]=10000.
        y[~visible]=1-y[~visible]
        self.assertEqual(model,regress(p,y,x,visible))
        x[-1]=np.nan
        signal=revision(p,innovation(p,x,model),5.)
        self.assertTrue(np.all(np.ptp(signal,axis=1)<=LIMIT+1.e-9))
        self.assertGreater(signal[-2,1],signal[-2,0])
        self.assertEqual(0.,abs(signal[-1]).sum())

    def test_header_excludes_body(self):
        prior=np.full((1,3,2),.5)
        z=dict(p=prior,pred=np.zeros((1,3),int),off=prior*0,slope=prior*2,times=np.array([1,1,2]),
               title=np.array([[[.3,.65,.05]],[[.55,.4,.05]],[[.25,.7,.05]]]),
               doc=np.array([['a'],['b'],['c']]),wording=np.array([['u'],['v'],['']]))
        want=np.zeros((1,3),int)
        h=header(z,want)
        self.assertTrue(h['asked'].all())
        np.testing.assert_array_equal(h['request'],[[0,0,-1]])
        np.testing.assert_array_equal(h['p'][0,-1],prior[0,-1])
        # Another decision sharing the same issue time cannot be in its past.
        z['title'][0,0]=[.7,.25,.05]
        z['body']=np.zeros_like(z['title'])
        k=header(z,want)
        np.testing.assert_array_equal(h['p'][0,1],k['p'][0,1])

    def test_measurement(self):
        row=numeric('Demand probability (%) 21, demand probability (%) 47.')
        self.assertEqual(row['percent demand probability max'],.47)
        self.assertNotIn('percent demand probability stated',row)

    def test_budget(self):
        q=np.array([[1,0],[1,1]])
        ok=np.array([[True,False],[False,True]])
        z=dict(wording=np.array([['a','b'],['c','']]))
        np.testing.assert_array_equal(held(z,q,ok),[[1,-1],[-1,-1]])


if __name__=='__main__':unittest.main()

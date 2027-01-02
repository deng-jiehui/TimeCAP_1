import unittest
from value_validviews import np,DAY,HOUR,WINDOW,coverage,choices,shortlist,condition,SCALE,COVERAGE,FACTOR


class TestBriefing(unittest.TestCase):
    def setUp(self):
        t=1700000000//DAY*DAY;self.t=t
        self.v={'points':[(t+i*3*HOUR,dict(TEMP='55',RAIN='L'if i==2 else 'S',SLEET='C'))for i in range(9)],
                'periods':[(t-WINDOW,t,{SCALE[0]:'90',SCALE[1]:'20'}),
                           (t,t+WINDOW,{SCALE[0]:'30',SCALE[1]:'.3-.5'}),
                           (t+WINDOW,t+DAY,{SCALE[0]:'60',SCALE[1]:'0.1'})]}

    def test_slot_ends(self):
        x,m=coverage(self.v,self.t,self.t+DAY)
        self.assertEqual([x[0],x[4],x[6]],[3.,2.,55.])
        np.testing.assert_allclose(x[-3:],[60.,.3,.5])
        self.assertEqual(m[-1],(1<<12)+(1<<24))
        self.assertFalse(m[0]&(1<<24))
        self.assertTrue(m[0] & 1)

    def test_refuse_missing(self):
        del self.v['points'][2]
        x,m=coverage(self.v,self.t,self.t+DAY)
        self.assertTrue(np.isnan(x[0]))
        self.assertEqual(m[0],0)
        self.assertEqual(x[-3],60.)

    def test_identity(self):
        self.assertTrue(np.isnan(condition(dict(RAIN='ZZ'),['RAIN'])))
        self.assertEqual(condition(dict(SNOW='C'),['RAIN']),0.)

    def test_unordered(self):
        t=self.t
        d=dict(times=np.array([t,t,t+DAY,t+3*DAY]))
        s=t+np.arange(-17,68)*HOUR
        fn=shortlist(d['times']);g={}
        for u in np.random.default_rng(2026).permutation(s):
            if fn(u,g):g[u]={}
        a=np.array(sorted(g))
        for lag in COVERAGE:
            i,j=choices(d,s,lag),choices(d,a,lag)
            np.testing.assert_array_equal(s[i],a[j])
            self.assertTrue(np.all(a[j]+lag<d['times']))

    def test_old(self):
        d=dict(times=np.array([3*DAY,4*DAY]))
        self.assertEqual(choices(d,np.array([DAY,3*DAY]),0).tolist(),[-1,1])


if __name__=='__main__':unittest.main()

import unittest
import numpy as np
import value_gaugetrial as r
import value_gaugeorders as o


class Reservation(unittest.TestCase):
    def test_invoice(self):
        q={k:np.array([-1,4,1000,21])for k in r.VERSIONS}
        q[r.BOTH]=np.array([81,21,-1,1000])
        x,y=r.layout(q)
        np.testing.assert_equal(x,[4,21,81,1000])
        np.testing.assert_equal(y[r.BOTH],[2,1,-1,3])
        np.testing.assert_equal(y[o.AUTO],[-1,0,3,1])

    def test_restrict(self):
        scripts=[[0,[2,1],[1,2]],[0,[1,2],[2,1]],[1,[1,2],[2,1]]]
        d=o.restrictions(scripts,[0,1,2],1)
        self.assertEqual(d,{o.TOP_MATCH:[0,1],o.FOCAL_MATCH:[1],o.OBJECT_MATCH:[1,2]})

    def test_abstain(self):
        menu=[[0,[2,1],[1,2]],[0,[1,2],[2,1]],[1,[1,2],[2,1]]]
        options={k:[1]for k in r.TOOLS}
        options[o.AUTO]=[0,1,2]
        links={k:{'1':1}for k in r.COUPLED}
        links[r.TITLE]['1']=-1
        frame=dict(menu=menu,options=options,links=links)
        score=np.array([[.9,.7,1.],[.9,0.,.5],[.3,.1,.5]])
        allow=np.array([True,True,False])
        out=o.assign(frame,allow,score,score,score,score,score,score)
        np.testing.assert_equal(out[r.BOTH],[1,-1,-1])
        np.testing.assert_equal(out[r.TITLE],[-1,-1,-1])
        np.testing.assert_equal(out[r.TOP_MATCH],[0,-1,-1])
        np.testing.assert_equal(out[r.MANDATORY],[1,1,1])
        np.testing.assert_equal(out[r.AUTO],[2,0,-1])
        np.testing.assert_equal(out[r.SAME],[2,-1,-1])
        np.testing.assert_equal(out[r.OBJECT_MATCH],[2,-1,-1])
        np.testing.assert_equal(out[r.FOCAL_MATCH],[1,-1,-1])


if __name__=='__main__':unittest.main()

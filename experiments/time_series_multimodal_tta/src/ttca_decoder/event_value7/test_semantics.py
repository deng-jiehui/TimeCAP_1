import unittest
import numpy as np
from value_lens import solve_pair
from value_shared import history,positions
from value_news import choose,rename,same_cost


class SemanticTests(unittest.TestCase):
    def data(self,n):
        return dict(clock=np.arange(n)*86400+3600,time=np.arange(n)*86400,
             publisher=np.repeat('agency',n),full=np.array(['a','b']*(n//2)),
             title=np.repeat('heading',n),p=np.tile([.5,.5],(n,1)))

    def test_blind(self):
        a=self.data(40)
        b=self.data(4)
        v={'a':np.array([1.,0.]),'b':np.array([0.,1.]),'heading':np.array([.6,.8])}
        y=np.arange(40)%2
        scores=solve_pair(a,b,y,v)
        swapped=solve_pair(a,dict(b,full=b['full'][::-1]),y,v)
        for label in ('blind','none','index'):
            np.testing.assert_array_equal(scores[label],swapped[label])
        self.assertGreater(scores['context'][0,0],swapped['context'][0,0])
        for p in scores.values():np.testing.assert_allclose(p.sum(1),1.)
        constant=dict(a,full=np.repeat('a',40))
        no=solve_pair(constant,b,y,v)
        np.testing.assert_array_equal(no['context'],no['blind'])

    def test_history(self):
        x=dict(publisher=np.full((3,3),'agency'),passage=np.array([['p','p','a'],['p','p','c'],['c','c','c']]),
            time=np.array([[3,3,1],[3,3,2],[2,2,2]]),doc=np.full((3,3),'doc'))
        i,j=history(x,'agency')
        np.testing.assert_array_equal(i,[0,1])
        self.assertEqual(list(x['passage'][i,j]),['p','c'])
        self.assertEqual(len(positions(dict(x,full=x['passage'],title=x['doc']),'agency')),5)
        other={k:v[:,::-1]for k,v in x.items()}
        a,b=history(other,'agency')
        np.testing.assert_array_equal(other['passage'][a,b],x['passage'][i,j])

    def test_arms(self):
        defs=[dict(arm=k+'_0',goal=0,mode=k)for k in ('repaired','ordinary','base')]
        score=np.array([[0.,1.,0.],[1.,0.,2.]])
        ctx=dict(defs=defs,score=score)
        j,ask=choose(ctx,'agent')
        np.testing.assert_array_equal(ask,[False,True])
        k=rename(ctx,j,'ordinary')
        np.testing.assert_array_equal(k,[1,1])
        ctx.update(a=dict(status=np.full_like(score,'search',dtype='U6'),
                    doc=np.full_like(score,'x',dtype='U1')),ok=np.ones_like(score,bool))
        np.testing.assert_array_equal(same_cost(ctx,j,ask,k),ask)


if __name__=='__main__':unittest.main()

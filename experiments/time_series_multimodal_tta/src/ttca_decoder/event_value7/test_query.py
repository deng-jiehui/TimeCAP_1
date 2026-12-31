"""Pre-search choice and one selected passage must behave the same on every task."""
from value_data import np,SEEDS
from value_goal import discussion,specific
from value_facttrial import intent,prior,WRITTEN
from value_fulfillment import move,confirm
from unittest.mock import patch
import unittest


def inputs():
    shape=(len(SEEDS),3)
    p=np.broadcast_to([.60,.40],(*shape,2))
    return dict(ids=['a','b','c'],p=p,pred=np.zeros(shape,int),off=np.zeros_like(p),slope=np.ones_like(p),
            times=np.arange(3),doc=np.array([['1'],['2'],['']]),wording=np.array([['get data'],['check'],['']]))


class Test(unittest.TestCase):
    def test_header_cannot_create_value(self):
        desc=(1.,'d','daily percent growth','measurement','lower')
        h={'t':{'observed':{'best':[dict(source='d',key='percent percent growth max')]}}}
        with patch('value_fulfillment.schedule',return_value=h):
            ok=confirm('t','cal',desc,'d','percent growth 33 percent')
            self.assertTrue(ok[-1])
            self.assertEqual(ok[0][1],.33)
            for source,body in [('d',''),('u','percent growth 33 percent')]:
                record,_,found=confirm('t','cal',desc,source,body)
                self.assertIsNone(record)
                self.assertFalse(found)

    def test_no_lookahead(self):
        z=inputs()
        plan={u:dict(status='search' if i<2 else 'stop',candidates=[7] if i==0 else [],id=u,
                     t=i,changed=i==0,query=z['wording'][i,0])for i,u in enumerate(z['ids'])}
        a,b=intent(z,[WRITTEN],plan)
        z['doc'][:]=''
        x,y=intent(z,[WRITTEN],plan)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,y)
        self.assertTrue(a[0].tolist()==[True,True,False] and b[0].tolist()==[True,False,False])

    def test_keep(self):
        z=inputs()
        for g in [1.,1.5]:
            current=prior(z,g)
            v=move(current,0,np.tile([-1.,1.],(3,1)),1.,np.array([False,True,True]))
            self.assertTrue(np.all(v['pred'][:,1]==1))
            np.testing.assert_array_equal(v['p'][:,::2],current['p'][:,::2])
            self.assertTrue(np.all(v['request'][:,0]<0))
            self.assertTrue(np.all(~v['observed'][:,2]))
            no=move(current,0,np.zeros((3,2)),1.,np.ones(3,bool))
            np.testing.assert_array_equal(no['p'],current['p'])

    def test_no_goal(self):
        self.assertEqual(discussion([],'a','b'),'')
        self.assertFalse(specific('a total of'))
        self.assertTrue(specific('release unemployment'))


if __name__=='__main__':unittest.main()

import unittest
from unittest.mock import patch
import numpy as np
import value_contexts
from value_contexts import selected,inputs
from value_wagers import settle,decide
from value_belief import channel_fit,outcomes,expected,answer,price,posterior,features,lead,validate,periods


def fixture(n=120,start=0):
    clock=np.arange(n)+start
    p=np.broadcast_to([.45,.55],(3,n,2)).copy()
    y=clock%2
    z=dict(times=clock,start=clock+1,end=clock+2,p=p,off=p*0,slope=np.ones_like(p)/64,y=y,
            ids=clock.astype(str),ix=clock,answer=np.column_stack([y,np.full_like(y,-1)]))
    z['pred']=posterior(z,p)
    z['x']=np.column_stack([features(z),lead(z)])
    return z


class Commitment(unittest.TestCase):
    def test_commit_before_observation(self):
        h=fixture()
        z=fixture(10,200)
        ctx=price(z,h,'joint','change')
        self.assertTrue((ctx['score'][:,0]>0).all())
        self.assertTrue((ctx['score'][:,1]==0).all())
        # Receiving either possible response moves the forecast in opposite directions.
        a=answer(z['p'],ctx['table'],np.zeros_like(z['answer']))
        b=answer(z['p'],ctx['table'],np.ones_like(z['answer']))
        self.assertTrue((a[:,:,0,0]>z['p'][:,:,0]).all())
        self.assertTrue((b[:,:,0,0]<z['p'][:,:,0]).all())
        basis=np.broadcast_to(z['p'][:,:,None],a.shape)
        avg=(ctx['table']*ctx['mass'][...,None]).sum(-2)
        np.testing.assert_allclose(avg,basis)
        np.testing.assert_array_equal(answer(z['p'],ctx['table'],-np.ones_like(z['answer'])),basis)
        z['answer'][:]=1-z['answer']
        z['y'][:]=1-z['y']
        new=price(z,h,'joint','change')
        for k in ('rate','table','score','utility','coverage','mass'):
            np.testing.assert_array_equal(new[k],ctx[k])

    def test_constant(self):
        h=fixture()
        h['answer'][:,0]=0
        z=fixture(7,142)
        L,prob=channel_fit(h,z['x'])
        full,mass=outcomes(z['p'],L)
        for obj in expected(z,z['p'],full,mass,prob):
            np.testing.assert_allclose(obj,0.,atol=1.e-12)
        self.assertTrue((prob[:,1]==0).all())

    def test_abstain(self):
        h=fixture()
        z=fixture(6,200)
        z['answer'][2,0]=-1
        a=dict(status=np.full((6,2),'search'),doc=np.full((6,2),'a'))
        a['status'][3,0]='stop'
        a['doc'][4,0]=''
        ctx=dict(price(z,h,'joint','change'),z=z,a=a,code=z['answer'],ok=z['answer']>=0,
                 source='word',defs=[dict(mode='initial'),dict(mode='defend')])
        col,ask=decide(ctx,'agent')
        ask[1]=False
        out=settle(ctx,col,ask)
        np.testing.assert_array_equal(out['p'][:,1:5],z['p'][:,1:5])
        np.testing.assert_array_equal(out['request'][0],[0,-1,0,-1,0,0])
        np.testing.assert_array_equal(out['observed'][0],[True,False,True,False,False,True])
        np.testing.assert_array_equal(settle(ctx,col,ask,'ignore')['p'],z['p'])
        self.assertTrue((out['pred'][:,0]==0).all())

    def test_embargo(self):
        h=fixture()
        a,b=periods(h['times'],h['end'],True)
        validate(h,a,b,'joint',True)
        h['end'][a]=max(h['times'])
        with self.assertRaises(AssertionError):validate(h,a,b,'joint',True)


class Reader(unittest.TestCase):
    def test_distinct(self):
        data=dict(group=np.full(6,'g'),time=np.array([3,2,1,4,3,2]),
                   ix=np.array([0,0,1,1,2,3]),passage=np.array(['b','a','d','b','d','c']))
        np.testing.assert_array_equal(selected(data,'g'),[0,2,5])

    def test_no_leaking_values(self):
        d=dict(history=np.arange(2),query=np.arange(2,4))
        for j,k in enumerate(('header','numeric','content'),1):
            d['past_'+k]=d['now_'+k]=np.ones((2,1))*j
        with patch.object(value_contexts,'state',return_value=np.zeros((4,1))), \
             patch.object(value_contexts,'training',return_value=np.array([0,1])):
            for k,want in [('blind',[0,1]),('literal',[0,1,2]),('text',[0,1,3]),('full',[0,1,3,2])]:
                x,y,u=inputs('task',d,k)
                np.testing.assert_array_equal(x[0],want)
                np.testing.assert_array_equal(u,x)
                np.testing.assert_array_equal(y,[0,1])


if __name__=='__main__':unittest.main()

import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import value_actionmarket as m
import value_actionencode as e
import value_actioncredit as c
import value_actionfit as a


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        inner=nn.Module()
        inner.layers=nn.ModuleList([nn.Module()])
        inner.layers[0].mlp=nn.Module()
        inner.layers[0].mlp.down_proj=nn.Linear(12,8,bias=False)
        inner.norm=nn.LayerNorm(8)
        self.model=inner
        self.lm_head=nn.Linear(8,2,bias=False)


def case(t,i,ts,k=1):
    return dict(t=t,id=str(i),j=0,time=ts,count=k)


class Market(unittest.TestCase):
    def test_scope(self):
        a0=np.array([.3,.1,.0])
        a1=np.array([.9,.0,.1])
        self.assertEqual(m.scope(a0,a1,0),{0:'dynamic,previous,previous_question',1:'dynamic'})
        self.assertEqual(m.scope(a0,a1,2)[2],m.DRAFT)
        self.assertFalse(m.scope(a0*0,a1*0,-1))

    def test_no_returns_in_question(self):
        other={k:2. for k in c.DIMENSIONS}
        r=dict(request='REQUEST',content='ARTICLE',query='DRAFT',**other)
        x,y=list(e.prompt(r,e.FULL,['X']))
        self.assertIn('A. Request REQUEST',x)
        self.assertIn('B. Request REQUEST',y)
        self.assertEqual(list(e.prompt(r|dict(value='invented',label='unknown'),e.FULL,['X'])),[x,y])
        for q in e.prompt(r,e.ANON,['X']):
            for word in ('DRAFT','ARTICLE','REQUEST'):self.assertNotIn(word,q)

    def test_causal(self):
        fit=[case('a',1,1),case('b',1,5),case('c',1,7)]
        cal=[case('a',2,7),case('b',2,13),case('d',2,13)]
        y=[dict(deadline=k)for k in (2,7,11)]
        p,q=c.schedules(fit,cal,y,dict(a=7,b=13,d=13))
        self.assertEqual(p['actions'],[0])
        self.assertEqual(q['actions'],[0,1,2])
        self.assertEqual(q['forecast'],[1,2])

    def test_each_episode_one_vote(self):
        ids,w=a.episode_indices([[0,1,2,3],[6]])
        self.assertAlmostEqual(w[0],1/8)
        self.assertAlmostEqual(w[-1],.5)
        d=dict(actions=ids.tolist(),episodes=[[0,1,2,3],[6]],cut=9)
        e=[dict(gain=float(i),deadline=2)for i in range(7)]
        v,r=c.targets(d,e,c.GAIN,a.SEEDS[0])
        self.assertAlmostEqual(r*r,19.75)
        self.assertEqual(v[5],0.)
        rev,x=c.targets(d,e,c.PERMUTE,a.SEEDS[0])
        self.assertAlmostEqual(r,x)
        np.testing.assert_allclose(np.sort(v[:4]),np.sort(rev[:4]))
        e[6]['deadline']=9
        with self.assertRaises(AssertionError):c.targets(d,e,c.GAIN,a.SEEDS[0])

    def test_contrast(self):
        q=torch.tensor([[1.,4.],[4.,1.]])
        self.assertEqual(a.contrast(q).tolist(),[[-3.,-3.]])
        self.assertEqual(a.contrast(q.flip(0)).tolist(),[[3.,3.]])
        self.assertEqual(float(a.contrast(q[[0,0]]).mean()),0.)

    def test_factual_update(self):
        torch.manual_seed(a.SEED)
        net=Tiny()
        net.requires_grad_(False)
        weight=net.lm_head.weight.detach()
        x=dict(x=torch.randn(14,12),u=torch.randn(14,8))
        baseline=a.score(net,weight,x)
        d=dict(cut=100,episodes=[[0,1],[2,3,4],[5,6]],actions=list(range(7)))
        evidence=[dict(deadline=90,gain=.05*(i-3))for i in range(7)]
        adapter,loss,_=a.train(net,weight,x,baseline,evidence,d,a.GAIN,a.SEEDS[0])
        self.assertTrue(np.isfinite(loss).all())
        self.assertEqual(len(loss),3)
        h=a.score(net,weight,x,adapter)
        self.assertGreater((h-baseline).abs().max().item(),0.)
        np.testing.assert_array_equal(a.score(net,weight,x).detach().numpy(),baseline.numpy())
        self.assertTrue(all(u.grad is None for u in net.parameters()))


if __name__=='__main__':unittest.main()

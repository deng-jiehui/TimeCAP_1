"""Counterfactual coverage, header isolation and equality under identical primary evidence."""
import unittest
from unittest.mock import patch
from value_daytest import (value_dayheader as header,condition,SEED,MEAN,ARMS,REFERENCE,BLIND,WHOLE,FULL,BROAD,
     PEER,FIXED,CLOSE,deliver,delivers,REDACT,IMPOSE,OPTIONS,pairs,left,np)
from value_daytrade import rank
from value_dayblind import substitute,assign,trim,merge,UNAIDED,RANDOM
import value_daytest as study


def entry(i,flag=True):
    response=dict(used=flag,token='same'if flag else '',gain=i if flag else 0,net=0)
    return dict(question=dict(status='ok'),truth=i,returned={WHOLE:response,FIXED:response},excerpt=str(i))


def fixture(k=2):
    n,m=6,len(OPTIONS)
    p=np.ones((3,n,k))/k
    z=dict(ids=np.arange(n),off=0*p,slope=np.ones_like(p),p=p,pred=p.argmax(-1),
           times=100+np.arange(n))
    score=np.ones((n,m));score[2:4,3]=0.;score[4]=0
    orders=rank(np.ones_like(score,bool),score,score)
    present=np.ones((n,m),bool);present[5]=False
    rating=np.zeros((n,m,2*k+2));rating[:2,:,2]=1.;rating[2:5,:,-1]=1.
    raw=dict(key=np.where(present,'evidence',''),rating=rating,words=score.astype(int),
       match=np.where(present,1,-1),stamp=np.where(present,98,0),scans=present*30)
    other=np.zeros_like(rating);other[:5,:,-1]=1.
    masked=raw|dict(rating=other,key=np.where(present,'header',''))
    fit=dict(coef=np.zeros((condition(p.mean(0)).shape[1],k)),slope=1.,end=98,mode=BLIND)
    with patch.multiple(study,reserved=lambda *x:orders,history_check=lambda *x:raw,profile=lambda *x:fit,
             market=lambda *x:dict(coeff=np.ones((m,2)))):
        with patch.object(header,'controls',return_value=masked):
            out,report,receipts=delivers('t',z,CLOSE)
    return z,out,report,receipts


class TestResponses(unittest.TestCase):
    def test_trial(self):
        for k in (2,3):
            z,v,report,h=fixture(k)
            for key in ('p','pred'):
                np.testing.assert_equal(v[FULL][key],v[PEER][key])
                np.testing.assert_equal(v[REDACT][key],z[key])
                np.testing.assert_equal(v[FULL+'_title'][key],z[key])
            self.assertEqual(h[FULL]['modified'].sum(),2)
            self.assertEqual(h[FULL]['failed'].sum(),1)
            self.assertEqual(h[IMPOSE]['untaken'].sum(),0)
            self.assertEqual(h[IMPOSE]['outside'].sum(),3)
            self.assertEqual(len(report),len(ARMS))

    def test_coverage(self):
        n={k for pair in pairs(left())for k in pair}
        self.assertEqual(n,set(ARMS)|set(REFERENCE))
        self.assertEqual(len(n),len(ARMS)+len(REFERENCE))

    def test_disjoint(self):
        a={'t':{'1':{UNAIDED:'ask',RANDOM:'another'},'2':{RANDOM:'ask'}}}
        b={'t':{'0':{'policy':'ask'}}}
        part=trim(a,b)
        self.assertEqual(part['t']['2'],{})
        x=merge(a,part,b,{'t':{'1':{RANDOM:'new'}}},{'t':{'0':{'policy':'old'}}})
        self.assertEqual(x,{'t':{'1':{UNAIDED:'old',RANDOM:'new'},'2':{RANDOM:'old'}}})

    def test_reassign(self):
        group=[entry(i,i%2==0)for i in range(20)]
        index=assign(group,np.random.default_rng(SEED))
        v=[substitute(g,group[j])for g,j in zip(group,index,strict=True)]
        self.assertEqual(sorted(x['truth']for x in v),list(range(20)))
        for i,x in enumerate(v):
            self.assertEqual(i%2,x['truth']%2)
            self.assertNotEqual(i,x['truth'])
            self.assertEqual(x['excerpt'],str(i))
            self.assertEqual(x['returned'][FIXED]['gain'],x['truth']if i%2==0 else 0)
        with self.assertRaises(AssertionError):substitute(group[0],group[1])


if __name__=='__main__':unittest.main()

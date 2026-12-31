"""Guards for the prospective action learner, answer-order reversal and publisher measurements."""
from value_after import gates,features,similarity,strict,np
from value_consequence import plan,credits
from value_mechanisms import results
from value_weeklyclaims import signature,observations,delivered,PI,PIC,POS
import unittest


class Exposure(unittest.TestCase):
    def test_veto(self):
        answers={0:[.98,.02],1:[.02,.98],2:'A relevant city forecast'}
        def ok():return results([dict(keys=[0,1,2])],answers)[0]['admit']
        self.assertTrue(ok())
        answers[1]=answers[0]
        self.assertFalse(ok())

    def test_negative_utility_no_search(self):
        z=dict(ids=['u','v'],times=np.array([41,42]))
        r=dict(quality=.1,score=[-.05,.03],last=40,name='X',kind='overlap',title='source',n=80)
        a=plan(z,[r])
        self.assertEqual([v['request']for v in a],[False,True])
        with self.assertRaises(AssertionError):plan(z,[dict(r,last=41)])
        self.assertEqual(plan(z,[])[0]['topic'],'')

    def test_empirical_keep(self):
        p=np.full((3,50,2),.5)
        signal=np.ones((50,2))*[.3,-.3]
        edition=np.repeat(signal[:,None,:],2,axis=1)
        a=dict(p=p,pred=p.argmax(-1),off=np.zeros_like(p),slope=np.ones_like(p),
           y=np.ones(50,dtype=int),innovation=edition,prior=np.ones(50,bool),
           forecast=np.full_like(edition,.5),reference=p[0])
        x=features(a)
        paid=credits(a,'innovation')
        self.assertTrue((paid['direct']<0).all())
        self.assertTrue((paid['fresh']==0).all())
        out=gates(a,x,signal,'innovation')
        self.assertFalse(out['conditional'].any())
        self.assertFalse(out['fraction'].any())
        self.assertTrue(out['accept'].all())
        a['y'][:]=0
        out=gates(a,x,signal,'innovation')
        self.assertTrue((out['fraction']>0.).all())

    def test_versioned_percent(self):
        a='10.2% of the deaths occurring during the week ending April 4 were due to P&I.'
        b='12.8% of deaths were attributed to pneumonia, influenza, or COVID-19 (PIC).'
        c='From clinical laboratories No. of positive specimens (%) 1,020 (1.2%) 2,401 (1.8%)'
        raw=a+' '+b+' '+c
        doc=dict(content=signature(raw),body=raw)
        items=observations(doc)
        self.assertEqual(items[PI]['value'],10.2)
        self.assertEqual(items[PIC]['value'],12.8)
        self.assertEqual(items[POS]['value'],1.2)
        self.assertIsNone(delivered(doc,items[PI],1,len(raw)))
        self.assertEqual(delivered(doc,items[PI],0,len(a)),10.2)
        d=b.replace('12.8%','8.3%')+' '+b
        self.assertEqual(observations(dict(body=d,content=signature(d))),{})


if __name__=='__main__':unittest.main()

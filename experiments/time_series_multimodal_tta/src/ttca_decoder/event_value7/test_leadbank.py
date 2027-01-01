import unittest
from value_leadbank import order,descriptive,np
from value_leadjudge import prompt,LABELS,ORDER,TASKS


def row(k):
    return dict(issuer=k,title='release',topic='public',axis='early',expense=1,
       terms=['event','occurrence'],x=[9949000],label='future',timestamp=488)

class Outlets(unittest.TestCase):
    def test_no_clock(self):
        r=row('xx')
        v=descriptive(r)
        self.assertNotIn('future',v)
        self.assertNotIn('9949000',v)
        self.assertNotIn('488',v)
        self.assertIn('event',v)
        a,b=[prompt(TASKS[0],'new record',r,order_)for order_ in ORDER]
        for k,v in enumerate(LABELS):
            self.assertIn('ABC'[k]+': '+v,a)
            self.assertIn('CBA'[k]+': '+v,b)
        self.assertIn('new record',b)

    def test_zero_overlap(self):
        m=[row(k)for k in ('1','1','3','4')]
        ranks=order(np.array([.1,.2,.3,.5]),np.zeros(4),m)
        self.assertEqual([x['index']for x in ranks],[3,2,1])
        self.assertEqual([x['issuer']for x in ranks],['4','3','1'])
        ranks=order(np.array([.1,.2,.3,.5]),np.array([3.,0.,0.,0.]),m)
        self.assertEqual([x['index']for x in ranks],[0,3,2])

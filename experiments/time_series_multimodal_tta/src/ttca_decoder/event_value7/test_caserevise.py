import unittest
from value_caserevise import (np,MEASURED,clean,cycle,scores,HIDDEN,PAID,MOVED,
      MEASURES,FACTOR,NO_TOPIC,NO_WORD,NEITHER,SUBJECT,amounts_)
from value_caseindex import order as order_,questions,AUTO,ECHO,FIRST


class Grant(unittest.TestCase):
    def test_top(self):
        x=np.array([.96,.33,.01,.6])
        np.testing.assert_equal(order_(x,[1,2,3],{2}),[2,3,1])
        np.testing.assert_equal(order_(x,[1,2,3],set()),[3,1,2])

    def test_form(self):
        self.assertEqual(clean('STOP'),('stop',''))
        self.assertEqual(clean('1'),('invalid',''))
        self.assertEqual(clean('Ask if outflows >1%.'),('ok','Ask if outflows >1%'))
        self.assertFalse(clean('I cannot guess')[1])
        a=dict(t='weather_sf',arm=FIRST,b=1,topic='a known consequence',phrase='')
        self.assertEqual(set(dict(questions(a))),{AUTO,ECHO})
        c=dict(questions(a|dict(phrase='verify similar mornings')))
        self.assertEqual(c[FIRST],('verify similar mornings','a known consequence','verify similar mornings'))
        self.assertEqual(c[ECHO],(a['topic'],)*3)

    def test_rewards(self):
        for n in (2,3,6,23):
            a=[cycle(i,n)for i in range(n)]
            self.assertEqual(sorted(a),list(range(n)))
            self.assertTrue(all(i!=v for i,v in enumerate(a)))
        self.assertEqual(scores([2.],HIDDEN),scores([3.],HIDDEN))
        self.assertNotEqual(scores([2.],PAID),scores([3.],PAID))
        a={k:1. for k in MEASURES}
        self.assertEqual(amounts_([a|dict(used=0)]),[])
        self.assertEqual(amounts_([a|dict(used=1)]),[1.]*len(a))
        self.assertEqual(FACTOR[SUBJECT],(PAID,PAID))
        self.assertEqual(FACTOR[NEITHER],(HIDDEN,HIDDEN))
        self.assertEqual(FACTOR[NO_TOPIC],(HIDDEN,PAID))
        self.assertEqual(FACTOR[NO_WORD],(PAID,HIDDEN))


if __name__=='__main__':unittest.main()

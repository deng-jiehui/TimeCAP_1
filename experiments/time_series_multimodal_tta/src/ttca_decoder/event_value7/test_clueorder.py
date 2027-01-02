import unittest
import numpy as np
from value_clueorder import build,parse,ranges,display,nearest


class Contract(unittest.TestCase):
    def setUp(self):
        fields=[dict(service=s,subject=u,quantity=q)for s,u,q in
           [('a','o','pressure'),('a','o','humidity'),('b','o','pressure'),('a','y','wind')]]
        self.d=build(fields,[True,True,True,False])

    def test_object_and_measure_both_preexist(self):
        r=parse('O1 M2 S | rising moisture | humidity ahead of trough',self.d)
        self.assertEqual((r['field'],r['axis']),(1,-1))
        self.assertEqual(parse('O2 M1 F | pressure trend | nearby pressure trend',self.d)['field'],2)
        for line in ['O2 M2 F','O3 M3 S','O1 M2','O1 M2 F or S','O1 M1 UNKNOWN']:
            r=parse(line+' | pressure | rising pressure',self.d)
            self.assertEqual((r['field'],r['axis']),(-1,0))
        self.assertNotIn('wind',display(self.d))
        self.assertEqual(ranges([2,1,4,7,5]),'1-2,4-5,7')

    def test_no_search_and_unrestricted_search(self):
        self.assertEqual(parse('STOP',self.d)['status'],'stop')
        r=parse('NEWS | relief package | export controls relief package',self.d)
        self.assertEqual((r['status'],r['field'],r['axis']),('news',-1,0))
        for line in ['STOP | event | words here','NEWS | sales growth | sales growth',
              'O1 M2 F | quoted news | growth 2021','unavailable']:
            r=parse(line,self.d)
            self.assertNotIn(r['status'],('news','meter'))
            self.assertEqual(r['field'],-1)

    def test_nearest_has_no_values(self):
        self.assertEqual(nearest(['a','b'],np.eye(2),np.array([-.4,.7])),'b')


if __name__=='__main__':unittest.main()

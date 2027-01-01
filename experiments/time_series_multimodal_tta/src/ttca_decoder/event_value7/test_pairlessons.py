import unittest

import numpy as np
import value_pairlessons as lesson


class Examples(unittest.TestCase):
    def setUp(self):
        f=lesson.FRESH
        self.data=dict(view=f,brier=np.array([.02,.2,-.04,-.3,-.1,-.2]),
            net=np.zeros(6),excess=np.array([-.09,.09,.09,-.09,.15,-.15]),
            shown=list('abcdef'),
            d=dict(ptr=np.arange(0,7,2),pos=np.repeat(np.arange(3),2),served=np.ones(3,bool),
                slots=np.arange(6),time=np.full(6,-1,int),clocks=np.arange(3),ends=np.arange(3)+1,
                new=np.tile([-1.,1.],(6,1))))

    def test_least_bad_does_not_supply_teacher(self):
        x=lesson.alternatives(self.data,np.ones(3,bool),1)
        self.assertEqual(x['distinct'],1)
        self.assertEqual(x['possible'],3)
        self.assertEqual(x['examples'][0]['date'],0)
        self.assertEqual(lesson.alternatives(self.data,np.ones(3,bool),0)['distinct'],0)

    def test_cannot_recommend_one_already_picked(self):
        self.assertEqual(lesson.alternatives(self.data,np.ones(3,bool),1,[1,2,4])['distinct'],0)
        self.assertEqual(lesson.alternatives(self.data,np.ones(3,bool),1,[0,3,4])['distinct'],1)
        with self.assertRaises(ValueError):lesson.alternatives(self.data,np.ones(3,bool),1,[2,3,4])

    def test_both_issues_available_and_outcome_settled(self):
        self.data['d']['time'][0]=0
        with self.assertRaises(AssertionError):lesson.lesson(self.data,0,0,1)
        with self.assertRaises(AssertionError):lesson.lesson(self.data,0,0,2)
        with self.assertRaises(AssertionError):lesson.first(None,dict(examples=[dict(end=1)],fence=1),lesson.FACT)

    def test_same_rows_only_feedback_changes(self):
        x=lesson.lesson(self.data,0,1,0);y=lesson.lesson(self.data,0,0,1)
        self.assertEqual(x,y)
        a,b,c=[lesson.account([x],style)for style in lesson.PLANS]
        self.assertEqual(a[:-1],b[:-1])
        self.assertEqual(a[:-1],c[:-1])
        self.assertNotEqual(a[-1],c[-1])
        self.assertNotIn('+20',b[-1])

    def test_edit_neighborhood(self):
        q='common '*70
        text=lesson.render(dict(heading='q',before=q+'prior',after=q+'actual'))
        self.assertIn('prior',text)
        self.assertIn('actual',text)
        self.assertLess(len(text.split()),40)


if __name__=='__main__':unittest.main()

import unittest
from value_twosided import np,values,pair,TOPIC,TRANSLATED,empty,dictionary,PANEL
from value_specimens import scored


class OneArticle(unittest.TestCase):
    def test_contrast_changes_sign_on_swap(self):
        a,b=values(5,1,(('r',),('c','d')),50),values(1,5,(('c','d'),('r',)),50)
        self.assertAlmostEqual(a[0],-b[0])
        self.assertAlmostEqual(a[3],b[3])
        self.assertEqual(values(1,2,(('r',),('c','d')),500)[0],0.)

    def test_remove_overlap_and_empty(self):
        r=dict(channel='public/weather',subject_up='storms freezing',subject_down='rain freezing')
        site,u,v=pair(r,TOPIC)
        self.assertEqual((u,v),(('storm',),('rain',)))
        r['subject_up']='rain'
        self.assertIsNone(pair(r,TOPIC))
        self.assertEqual(dictionary(PANEL,'market market decline'),['decline','market'])

    def test_no_article(self):
        d=empty(3)
        self.assertTrue(np.isnan(d['raw']).all())
        self.assertTrue((d['members']<0).all())
        self.assertFalse(d['hit'].any())

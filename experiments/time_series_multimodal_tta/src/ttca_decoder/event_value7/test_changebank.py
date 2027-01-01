import unittest
from unittest.mock import patch
import numpy as np
import value_changebank as a
import value_changeprobe as p
import value_spanreader as r


def page(ts,*rows,source='zone'):
    return dict(issuer='test',stream=source,region='area',ts=ts,issued=ts-1,content=str(ts),
       title='sample',body='unverified example',spans=[dict(start=x,end=y,text=v)for x,y,v in rows])


class ChangeBank(unittest.TestCase):
    def test_no_work_on_identical(self):
        x=a.words('Same words, same passage with several points.')
        self.assertFalse(a.phrase_diff(x,x))
        self.assertEqual(a.phrase_diff(x,[]),'')
        self.assertEqual(a.phrase_diff([],a.words('First issue')),'first issue')

    def test_preserve_text_from_correct_version(self):
        x=a.words('a b c d e f g h')
        y=a.words('a b c d e rain g h')
        self.assertIn('rain',a.phrase_diff(x,y).split())
        self.assertNotIn('rain',a.phrase_diff(y,x).split())

    def test_intersection_only(self):
        x=page(3,(5,8,'cold'),(12,16,'sun'))
        y=page(4,(7,9,'rain'),(9,11,'gap'),(13,23,'warm'))
        self.assertEqual(a.align(x,y,6,15),[(7,8,'cold','rain'),(13,15,'sun','warm')])
        self.assertIsNone(a.contrast(x,y,17,19))

    def test_repeated_span_cannot_give_more_weight(self):
        x=page(2,(5,10,'same'),(5,10,'same'),(10,16,'same'))
        y=page(3,(5,16,'other'))
        self.assertEqual(a.align(x,y,7,16),[(7,16,'same','other')])

    def test_missing_validity(self):
        x=page(2,(5,None,'unspecified'))
        y=page(4,(5,12,'known'))
        self.assertIsNone(a.contrast(x,y,6,12))
        old=page(2,(5,6,'abc'),source='flu')
        current=page(4,(5,6,'abc'),source='flu')
        d=a.contrast(old,current,7,9)
        self.assertEqual(d['validity'],'consecutive')
        self.assertFalse(r.valid(d['items'][0],7,9))

    def test_issuer_region_and_order(self):
        x=page(2,(5,10,'R'))
        y=page(4,(5,10,'Q'))
        for v in (dict(issuer='other'),dict(region='another'),dict(stream='taf'),dict(ts=2)):
            with self.assertRaises(AssertionError):a.contrast(x,y|v,6,12)

    def test_prior_not_affected_by_future_release(self):
        original=page(4)
        new=page(5)
        all_={4:{'4':original},5:{'5':new}}
        self.assertEqual(a.former(([4,5],all_),new,8),original)
        all_[50]={'50':page(50)}
        self.assertEqual(a.former(([4,5,50],all_),new,8),original)
        all_[4]['tie']=page(4)
        self.assertIsNone(a.former(([4,5,50],all_),new,8))

    def test_query_eligible_only_if_clocked(self):
        self.assertTrue(r.valid(dict(start=2,end=4),2,6))
        with self.assertRaises(AssertionError):r.valid(dict(start=2,end=7),2,6)
        self.assertFalse(r.valid(dict(start=None,end=7),2,6))

    def test_permutation_is_undone(self):
        q=np.array([.1,.2,.3,.4])
        rows=[q[r.rotation(len(q),j)]for j in range(len(q))]
        np.testing.assert_allclose(r.inverse(rows),q)
        x=np.tile([[.1,.2,.7]],(3,1))
        np.testing.assert_allclose(r.inverse(x),[1/3]*3)

    def test_no_edited_words_means_no_features(self):
        a1=page(2,(7,8,'same common terms'))
        b1=page(3,(7,8,'same common terms'))
        rows=[{'series':[dict(a.contrast(a1,b1,6,9),cut=5)]}]*5
        all_=dict(p.matrices(rows,'series',4))
        self.assertTrue(np.isnan(all_['added']).all())
        self.assertTrue(np.isnan(all_['change']).all())
        self.assertTrue(np.isfinite(all_['after']).all())


if __name__=='__main__':unittest.main()

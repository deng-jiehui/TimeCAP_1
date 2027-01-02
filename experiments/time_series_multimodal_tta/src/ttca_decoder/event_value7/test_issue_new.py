"""Origin clocks, page offsets, retrieval, cue validity, and ablation pairing."""
import unittest
from unittest.mock import patch
import numpy as np
import value_appendices as a
import value_issuequery as q
import value_issuefiles as i
import value_issuenext as n
import value_issuelexicon as b
import value_issueask as k


class TestNewArrivals(unittest.TestCase):
    def test_exact(self):
        body=' '.join(['The committee discussed the outlook. Growth is slowing.']*108)
        pos=list(a.pieces(body))
        self.assertEqual(''.join(body[l:r]for l,r in pos),body)
        self.assertGreater(len(pos),2)

    def test_release(self):
        with patch.object(a,'ready',lambda:[dict(available=102,published=101)]):
            self.assertEqual(a.visible(102),-1)
            self.assertEqual(a.visible(103),a.FIRST_ID)
            self.assertEqual(a.visible(104,2),-1)
            self.assertEqual(a.visible(105,2),a.FIRST_ID)
            self.assertEqual(a.visible(109,0,5),-1)

    def test_duplicates(self):
        score=np.array([[.4,.4],[.4,.8],[.4,.8]])
        self.assertEqual(q.choose(score,np.array([2,2,3]),np.array([5,1,0])).tolist(),[2,2])
        self.assertEqual(q.choose(score,np.array([2,2,2]),np.array([5,1,3])).tolist(),[1,1])

    def test_two_sections(self):
        d=dict(owner=np.array([1,1,2]),time=np.array([2,2,7]),keys=np.arange(3),j=np.arange(3))
        m=dict(times=np.array([3]),ptr=np.array([0,2]),title_index=np.array([0,1,2,3]))
        with patch.object(q,'visible',lambda t,u:q.FIRST_ID):
            v=q.view(d,np.arange(3),m,8,start=3)
            self.assertEqual(v['ids'].tolist(),[2,q.FIRST_ID])
            self.assertEqual(v['j'].tolist(),[2,q.FIRST_ID,q.FIRST_ID+1])
            self.assertEqual(q.open_sections(v,np.array([1,0])).tolist(),[1,2,0])
            self.assertFalse(len(q.view(d,np.arange(3),m,8,start=8)['j']))

    def test_ties(self):
        left=np.array([0,2,2])
        with patch.object(n,'eligible_days',lambda t,s:(left,dict(times=np.array([2,2,4])))):
            d=dict(left=left,starts=np.array([0,1,1,2]),times=np.array([1,3]),date=np.array([0,2]),
                   cut=np.array([2,2,4]))
            self.assertEqual(n.detect('stub','unused','?',d),1)
            with self.assertRaises(AssertionError):n.detect('stub','unused','?',d|dict(starts=np.array([0,1,2,3])))

    def test_match(self):
        self.assertEqual(i.match('risks risk and risks'),('risk',))
        self.assertEqual(i.match('NWS NYC!'),('nws','nyc'))
        self.assertEqual(i.match('prices'),i.match('price'))

    def test_missing(self):
        for test in ('STOP now','Q | q','left | right | below','* | except','and','\x60STOP\x60'):
            self.assertNotEqual(b.parse(test)[0],'ok')
        self.assertEqual(b.parse('STOP'),('stop',''))
        self.assertEqual(b.parse('any wind | -',False),('ok','wind'))
        self.assertEqual(b.parse('rain',False)[0],'invalid')
        self.assertEqual(b.parse('rapid rises | rapid decline',False)[0],'invalid')
        self.assertEqual(b.parse('storm | calm',False),('ok','storm | calm'))

    def test_only_latest(self):
        heads=[{'job','update'},{'job','update','preview'},{'job','update'},{'update'}]
        def test(c):
            return b.positions(heads,np.array([0,0,0,1]),np.array([1,3,2,5]),np.array([7,4,5,6]),3,c)
        self.assertEqual(test('job update | preview').tolist(),[2,-1,-1])
        self.assertEqual(test('job update').tolist(),[1,-1,-1])
        self.assertEqual(test('job profit').tolist(),[-1,-1,-1])
        self.assertEqual(test('').tolist(),[-1,-1,-1])
        self.assertEqual(test('*').tolist(),[1,3,-1])

    def test_grade(self):
        x=np.array([[.3,-.1,.6],[-.4,-.5,.9]])
        np.testing.assert_equal(b.stable(x),[0.,.1,.6])
        np.testing.assert_equal(b.stable(-x),b.stable(x))
        self.assertEqual(b.grade(dict(words=[]),0,1),0.)

    def test_message(self):
        self.assertEqual(len(k.SCHEME),7)
        self.assertEqual(k.SCHEME[k.NO_WORD],(k.PAID,k.HIDDEN))
        self.assertEqual(k.SCHEME[k.NO_TOPIC],(k.HIDDEN,k.PAID))


if __name__=='__main__':unittest.main()

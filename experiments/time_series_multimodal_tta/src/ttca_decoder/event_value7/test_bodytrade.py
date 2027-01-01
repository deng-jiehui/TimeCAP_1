"""Control language cannot enter the search words. Equal texts must have equal effects."""
import unittest
from unittest.mock import patch
import contextlib
import io
import runpy
import pathlib
import sys
import numpy as np
from value_keywordclean import normalize,clean,compress,UPDATE,READY,KEYWORD
from value_bodytrade import received,verify_pair


class TestBodyTrade(unittest.TestCase):
    def test_normalize(self):
        parent=dict(tag='1_low',query='look for low level convergence',status=READY,author=UPDATE)
        added=parent|dict(author=UPDATE+KEYWORD,action=READY,query='KEEP strong low level convergence')
        r=clean([parent,added])
        self.assertEqual(r[0],parent)
        self.assertEqual(r[1]['query'],'strong low level convergence')
        self.assertEqual(r[1]['action'],'prefix_removed')
        self.assertEqual(r[2]['query'],'low level convergence')
        self.assertEqual(added['query'],'KEEP strong low level convergence')
        same=normalize(added|dict(action='keep',query=parent['query']),parent)
        self.assertEqual(same['query'],parent['query'])
        rejected=normalize(added|dict(query='KEEP short'),parent)
        self.assertEqual(rejected['action'],'fallback')
        self.assertEqual(rejected['query'],parent['query'])
        self.assertEqual(compress('in the rain'),'in the rain')

    def test_rejected_skipped_missing(self):
        p=np.tile(np.array([.7,.3]),(4,1))
        offers=np.array([[7,4],[9,2],[5,3],[-1,1]])
        q=np.array([-1,1,0,0]);steps=np.zeros((4,2,2))
        steps[:,1]=np.array([-.1,.1])
        steps[2,0]=np.array([.1,-.1])
        got,raw,change=received(q,offers,steps,np.array([1,0],bool),p)
        np.testing.assert_array_equal(got,[False,True,True,False])
        np.testing.assert_array_equal(change[1],[-.1,.1])
        self.assertFalse(change[[0,2,3]].any());self.assertTrue(raw[2].any())
        steps[3,0,0]=.01
        with self.assertRaises(AssertionError):received(q,offers,steps,np.ones(2,bool),p)

    def test_invariance(self):
        x=np.array([[1,0,1]])
        a=dict(request=np.array([[-1,0,0]]),observed=np.array([[0,1,1]],bool),p=x,pred=x,step=x)
        b=a|dict(request=np.array([[-1,1,1]]),p=x.copy())
        fragments=np.array([[-1,-1],[6,6],[1,2]])
        b['p'][0,2]=4
        verify_pair(a,b,fragments)
        b['p'][0,1]=4
        with self.assertRaises(AssertionError):verify_pair(a,b,fragments)

    def test_help(self):
        for name in ('keywordclean','bodytrade'):
            path=pathlib.Path(__file__).with_name('value_'+name+'.py')
            with patch.object(sys,'argv',[str(path),'--help']),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit)as code:runpy.run_path(str(path),run_name='__main__')
                self.assertEqual(code.exception.code,0)


if __name__=='__main__':unittest.main()

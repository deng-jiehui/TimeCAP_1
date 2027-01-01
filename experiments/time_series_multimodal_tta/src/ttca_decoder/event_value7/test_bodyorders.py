"""Test the actual entry points as well as the functions used as libraries."""
import unittest
import runpy
import pathlib
import contextlib
import sys,io
from unittest.mock import patch
import numpy as np
from value_bodyorders import equivalent,reserve,CELLS,ALONE,ROBOT,READY,UPDATE,MISTAKE


class TestOrders(unittest.TestCase):
    def test_cli(self):
        for name in ('searchrevision','bodyresponse','meaningterms','exemplars','bodypolicy','bodyorders',
                     'meaningbank','fragmentindex','bodyheader','factscope','factedit'):
            path=pathlib.Path(__file__).with_name('value_'+name+'.py')
            with self.subTest(name=name),patch.object(sys,'argv',[str(path),'--help']):
                buf=io.StringIO()
                with contextlib.redirect_stdout(buf),self.assertRaises(SystemExit)as code:
                    runpy.run_path(str(path),run_name='__main__')
                self.assertEqual(code.exception.code,0)
                self.assertIn('usage',buf.getvalue())

    def test_matched_topic(self):
        q=dict(tag='1_low',task='sample',target=1,sign='low',status=READY)
        p=[q|dict(author=k)for k in CELLS['purchase'].values()]
        p[1]['status']='stop'
        target=np.array([0,-1,0])
        self.assertEqual(equivalent(p,target,UPDATE).tolist(),[-1,-1,-1])
        paid=reserve(p,{ALONE:target,ROBOT:target})
        self.assertEqual(paid['agent_purchase_initial'].tolist(),target.tolist())
        for code in CELLS['purchase']:
            self.assertEqual(paid['agent_purchase_'+code+'_common'].tolist(),[-1,-1,-1])
        p[1]['status']=READY
        paid=reserve(p,{ALONE:target,ROBOT:target})
        self.assertEqual(paid['machine_purchase_revised_common'].tolist(),[1,-1,1])


if __name__=='__main__':unittest.main()

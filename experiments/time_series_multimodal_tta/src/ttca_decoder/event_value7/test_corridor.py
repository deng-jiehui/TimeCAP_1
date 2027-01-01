import unittest
from urllib.parse import urlparse,parse_qs
from value_corridor import network,geodesic
from value_specials import entries,address,START,STOP
from value_outreach import GENERIC,LENSES,VERSUS,prompt,TASKS
from unittest.mock import patch


class PublicEvidence(unittest.TestCase):
    def test_geography(self):
        pts=dict(A=(0.,0.),B=(0.,.75),C=(0.,1.),D=(0.,2.),E=(0.,-2.),F=(4.,4.))
        candidates={k:dict(code=k,lat=p,lon=q)for k,(p,q)in pts.items()}
        out={r['code']:r for r in network(candidates,(0,0))}
        self.assertEqual(set(out),set('ABDE'))
        self.assertEqual(out['B']['direction'],'east')
        self.assertEqual(out['E']['direction'],'west')
        self.assertEqual(out['A']['ring'],0)
        self.assertLess(geodesic((0,179.5),(0,-179.5))[0],112)

    def test_archive(self):
        options=parse_qs(urlparse(address(['A','B'])).query)
        self.assertEqual(options['data'],['metar'])
        self.assertEqual(options['report_type'],['3','4'])
        self.assertEqual(options['station'],['A','B'])
        self.assertEqual(options['tz'],['Etc/UTC'])
        for d in (('ABC',START),('XYZ',STOP)):
            body=('station,valid,metar\n'+d[0]+','+d[1]+' 00:00,message\n').encode()
            self.assertRaises(AssertionError,list,entries(body,['XYZ']))
        body=('station,valid,metar\nXYZ,'+START+' 00:10,message,with comma\n').encode()
        self.assertEqual(next(entries(body,['XYZ']))[2],'message,with comma')

    def test_counterfactual_prompt(self):
        row=dict(origin='first',other='second',trials=42,errors=10,unreachable=4,
             vocab=dict(taught=[dict(title='example',contrast=1.)],displaced=[dict(title='moved',contrast=0.)]))
        with patch('value_outreach.fixed',return_value=['past']):
            a,b,c=(prompt(TASKS[0],row,k,1)for k in VERSUS)
        self.assertNotIn('42',a)
        self.assertNotIn('example',c)
        self.assertIn('example',b)
        self.assertIn('moved',c)
        for item in (a,b,c):self.assertIn('STOP',item)

"""No counterfactual flag may change the presented practice documents."""
import unittest
from unittest.mock import patch
import numpy as np
from value_searchrevision import (samples,reform,edit,UPDATE,HIDDEN,SHIFT,READY,UNCHANGED)


class TestRevision(unittest.TestCase):
    def test_decisions(self):
        x=dict(status=READY,query='hard landing')
        self.assertEqual(edit('KEEP.',x),(READY,'hard landing',UNCHANGED))
        self.assertEqual(edit('STOP',x),('stop','','stop'))
        self.assertEqual(edit('STOP',x,False)[0],'abstained')
        self.assertEqual(edit('rain in 2019',x)[0],'dated')
        self.assertEqual(edit('front stalls to the east',x),(READY,'front stalls to the east',READY))

    def test_fixed_excerpts(self):
        rewards={UPDATE:np.array([.2,-.3,.9,.8]),SHIFT:np.array([-.4,.2,-.8,-.1])}
        with patch('value_searchrevision.text',side_effect=lambda j:'line '+str(j)):
            a=samples(np.array([3,-1,4,3]),rewards,np.arange(4))
        self.assertEqual([u['date']for u in a],[2,3])
        self.assertEqual([u['segment']for u in a],[4,3])
        self.assertEqual([u['reward'][UPDATE]for u in a],[.9,.8])
        self.assertEqual(samples(np.array([-1,-1]),rewards,[1,2]),[])

    def test_hidden_only_removes_annotations(self):
        t='weather_sf'
        r=dict(gain=.2,net=1.,baseline=0.,better=2,worse=0)
        s=dict(target=1,sign='high',initial='front stalls',status=READY,n=4,hits=3,
             samples=[dict(reward={UPDATE:.3,SHIFT:-.8},excerpt='Identical evidence')],
             score={UPDATE:r,SHIFT:r})
        with patch('value_searchrevision.contexts',return_value={t:{'1':dict(fields=['existing report'])}}):
            prompts=[reform(t,s,v)for v in (UPDATE,HIDDEN,SHIFT)]
        for x in prompts:self.assertIn('Identical evidence',x)
        self.assertIn('(helped)',prompts[0])
        self.assertIn('(hurt)',prompts[2])
        self.assertNotIn('reduction',prompts[1])
        self.assertNotIn('(hurt)',prompts[1])


if __name__=='__main__':unittest.main()

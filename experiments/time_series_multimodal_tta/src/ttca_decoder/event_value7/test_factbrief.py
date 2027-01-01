import unittest
import numpy as np
from value_factbrief import groups,pairs,vocabulary,task,VOID,SUPERVISED,SHIFT
from value_oppose import grade
from value_data import TASKS
from value_topicviews import DESK


class EvidenceTeaching(unittest.TestCase):
    def test_different_receipts_without_reuse(self):
        p=np.array([.1,.1,.3,.5,.4,.3])
        y=np.array([True]*3+[False]*3)
        ix=list('abcdef');txt=dict(zip(ix,['x','x','y','z','z','w']))
        chosen=pairs(ix,p,y,txt,TASKS[0])
        self.assertEqual(len(chosen),2)
        self.assertTrue(all(y[a]and not y[b]for a,b in chosen))
        self.assertEqual(len({txt[ix[j]]for ab in chosen for j in ab}),4)

    def test_control_hides_only_feedback(self):
        c=dict(t=TASKS[0],side=1,service=DESK,proper=dict(support=['a'],opposition=['b']),
          placebo=dict(support=['b'],opposition=['a']),cards=[dict(text='case1',label=1,sham=0)])
        self.assertIn('Inside this class | case1',task(c,SUPERVISED))
        self.assertIn('Outside this class | case1',task(c,SHIFT))
        self.assertIn('Unknown this class | case1',task(c,VOID))
        self.assertEqual(list(groups(2)),[1])
        self.assertEqual(list(groups(3)),[0,1,2])

    def test_ambiguous_rejected(self):
        v=np.array([[.2,.3,.5],[.2,.3,.5]])
        self.assertEqual(grade(v),'other')
        self.assertEqual(grade(v[:,::-1]),'conflict')
        self.assertEqual(grade(np.stack([v[0],v[0,::-1]])),'unstable')
        self.assertEqual(grade(np.full_like(v,1./3.)),'unstable')


if __name__=='__main__':unittest.main()

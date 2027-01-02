import unittest
from test_cluegrade import simulated
from value_caseimpact import (np,TASKS,FIXED,ROUTINE,MODES,CHOICES,ADAPT,AUTO_POLICY,SAME,
     PRICE,KEEP,PRIMARY,OTHER,STAGES,name,estimate)


class Impact(unittest.TestCase):
    def test_price_and_shrinkage(self):
        q,y=simulated()
        names=[name(m,a)for m in MODES for a in CHOICES]+[FIXED,ROUTINE]
        d={k:q[k]for k in ('stages','times','dates','ids')}
        d['arms']=np.array(names)
        d['p']=np.tile([.65,.35],(len(names),3,len(y),1))
        d['field']=np.zeros((len(names),len(y)),int)
        d['key']=np.full(d['field'].shape,'x')
        d['articles']=d['field']==0
        for m in (PRICE,SAME):d['p'][names.index(name(m,ADAPT)),:,y==1]=[.4,.6]
        for m in (KEEP,SAME):d['p'][names.index(name(m,AUTO_POLICY)),:,y==1]=[.4,.6]
        d['pred']=d['p'].argmax(-1)
        out=estimate({t:d for t in TASKS},{t:y for t in TASKS},blocks=(8,),reps=30)
        self.assertEqual(sum(bool(r['primary'])for r in out['paired']),len(PRIMARY))
        self.assertEqual(len(out['changes']),len(STAGES)*len(TASKS)*(len(PRIMARY)+len(OTHER)))
        for r in out['cross']:
            if r['task']!='equal7':continue
            expected='bids'if r['policy']==ADAPT else 'amount'
            self.assertAlmostEqual(r['f1'],2/3 if r['effect']==expected else 0.)


if __name__=='__main__':unittest.main()

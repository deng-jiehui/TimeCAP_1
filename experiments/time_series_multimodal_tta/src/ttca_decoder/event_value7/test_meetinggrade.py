import unittest
from test_cluegrade import simulated
from value_meetinggrade import (np,TASKS,PRIMARY,SECONDARY,ARMS,MODES,ACTUAL,FORCE_KEY,
     FIXED,ROUTINE,tag,NORMAL,EXPAND,BOTH,OLD,bootstrap,movement,verify,patch)
import value_meetinggrade


def sample():
    q,y=simulated()
    a=np.array([tag(m,k)for m in MODES for k in ARMS]+[FIXED,ROUTINE])
    d={k:q[k]for k in ('times','dates','ids','stages')}
    d['ix']=d['times']
    d['arms']=a
    d['p']=np.tile([.65,.35],(len(a),3,len(y),1))
    d['key']=np.full((len(a),len(y)),'old')
    for k in NORMAL:d[k]=np.full((len(a),len(y)),k=='articles')
    for m in (EXPAND,BOTH):
        j=list(a).index(tag(m,ACTUAL))
        d['p'][j,:,y==1,:]=[.42,.58]
        d['key'][j]='new'
    d['pred']=d['p'].argmax(-1)
    base=d|dict(arms=np.array([*ARMS,FIXED,ROUTINE]))
    for k in ('p','pred','articles','quantities'):
        base[k]=np.concatenate([d[k][:len(ARMS)],d[k][-2:]])
    return d,y,base


class Grade(unittest.TestCase):
    def test_weighting(self):
        d,y,base=sample()
        with patch.object(value_meetinggrade,'frozen',return_value=base):
            verify(TASKS[0],d)
            d['key'][list(d['arms']).index(tag(BOTH,ACTUAL))]='old'
            with self.assertRaises(AssertionError):verify(TASKS[0],d)

    def test_blocks(self):
        d,y,_=sample()
        b=bootstrap({t:d for t in TASKS},{t:y for t in TASKS},reps=30,blocks=(8,))
        f={r['effect']:r['f1']for r in b['cross']if r['setting']==ACTUAL and r['task']=='equal7'}
        self.assertAlmostEqual(f['library'],2/3)
        self.assertAlmostEqual(f['horizon'],0.)
        self.assertAlmostEqual(f['interaction'],0.)
        self.assertEqual(sum(bool(r['primary'])for r in b['paired']),len(PRIMARY))

    def test_record(self):
        d,y,_=sample()
        m,r=movement(TASKS[0],d,y)
        self.assertEqual(len(m),2*(len(PRIMARY)+len(SECONDARY)))
        self.assertEqual(len(r),2*len(d['arms']))
        f=[row for row in m if (row['left'],row['right'])==(tag(BOTH,ACTUAL),tag(BOTH,FORCE_KEY))]
        self.assertEqual(sum(z['fixes']for z in f),16)
        self.assertEqual(sum(z['text_flips']for z in f),16)
        self.assertEqual(sum(z['displaced']for z in f),32)
        self.assertEqual(sum(z['harms']for z in f),0)


if __name__=='__main__':unittest.main()

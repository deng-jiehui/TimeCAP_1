import unittest
from unittest.mock import patch
from value_unanchored import grammar,mask
from value_localtrial import primary,further,pairs,ARMS,PRIOR,PRIMARY,GROUPS
from value_localmenu import CURRENT,BOTH,REDACT,ALWAYS,SAME,WITHIN,SAME_SAMPLES,FIXED,USABLE,TWO,UNIFORM,ONLY,RAW,FORCE,decide
from value_localread import resolve_all,pack,np
from test_localmenu import proposal,history


class TestAnonymous(unittest.TestCase):
    def test_strict(self):
        m={0:'high pressure',1:'low pressure'}
        d={0:{0:['XYZ','ABC stock'],1:['AAA']},1:{2:['XYZ']}}
        f=lambda q,k=-1:grammar(q,m,d,k)
        self.assertEqual(f('High pressure at XYZ'),0)
        self.assertEqual(f('ABC Stock in high pressure',0),0)
        self.assertEqual(f('AAA',0),1)
        self.assertEqual(f('XYZ',1),2)
        self.assertEqual(f('XYZ'),-1)
        self.assertEqual(f('low pressure on XYZ',0),-1)
        self.assertEqual(f('high pressure at XYZ plus AAA'),-1)
        self.assertEqual(f('higher pressure at XYZ'),-1)
        self.assertEqual(f('storm at XYZ'),-1)
        self.assertEqual(f('low pressure forecast near XYZ'),-1)
        self.assertEqual(f('high pressure'),0)
        d[0][1].append('XYZ')
        self.assertEqual(f('XYZ',0),-1)

    def test_mask_previous_only(self):
        r=dict(t='one',service='two',answer=3,topic='movement',metric=0)
        lines=['task','class','aim','archive','Your first draft: movement | XYZ','Archive matched: amount at XYZ']
        msg='\n'.join(lines+['XYZ and ABC','subsequent proposal XYZ'])
        with patch('value_unanchored.lesson',return_value=lines),\
             patch('value_unanchored.handles',return_value=({0:'amount'},{})):
            v=mask(r,msg)
        self.assertEqual(v.count('XYZ'),2)
        self.assertEqual(v.count('[hidden]'),2)
        self.assertTrue(v.endswith('XYZ and ABC\nsubsequent proposal XYZ'))

    def test_family(self):
        self.assertEqual(len(set(ARMS)),len(ARMS))
        self.assertEqual(len(GROUPS),5)
        self.assertGreater(len(pairs(primary())),40)
        self.assertGreater(len(pairs(further())),25)
        self.assertTrue(all(set(v).issubset(ARMS)for v in GROUPS.values()))
        self.assertTrue(set(k for a in pairs(primary())for k in a).issuperset(set(k for a in GROUPS.values()for k in a)))

    def test_all_arms(self):
        z=history();d=proposal()
        d['slots'].append(dict(arm=FIXED,a=0,b=2,options=[1]))
        h={k:np.ones((4,4))for k in (TWO,UNIFORM,ONLY,RAW,FORCE)}
        with patch('value_localmenu.pricing',return_value=h):
            u=decide('t',z,d)
        self.assertFalse(np.array_equal(u[FIXED],u[BOTH]))
        g=pack(4,4,3)
        for field in ('seen','known','bill','latest','evidence','period','unit','metric','service'):
            g[field][:]=1
        for k in USABLE:
            g['a'][k][:]=1.
            g['valid'][k][:]=True
            g['shift'][k][:]=[.6,-.6,0.]
        with patch('value_localread.collect',return_value=g):
            scores,rows,trace=resolve_all('t',z,u,d['terms'])
        self.assertEqual(set(scores),set(ARMS))
        for k in ('',CURRENT):
            np.testing.assert_equal(scores[k+REDACT]['p'],z['p'])
            np.testing.assert_equal(trace[k+BOTH]['q'],trace[k+ALWAYS]['q'])
            np.testing.assert_equal(trace[k+SAME_SAMPLES]['untaken'],trace[k+WITHIN]['untaken'])


if __name__=='__main__':unittest.main()

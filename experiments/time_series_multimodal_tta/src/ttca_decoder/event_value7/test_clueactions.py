import unittest
from value_clueactions import (np,policy,pack,automatic,listed,ACTIONS,DIRECT,BELIEF,INVERSE,ACTUAL,
    MUTE,ONLY,RAW,FOIL,SWAP,DEFAULT,TURN,VALID,mainkey,BOTH,CONCEAL,action,MAXIMUM)


def prior(n=4):
    p=np.tile([.60,.40],(3,n,1))
    return dict(p=p,pred=p.argmax(-1),off=p*0,slope=1+p*0,y=np.arange(n)%2)


class Ledger(unittest.TestCase):
    def test_disagreement_and_missing(self):
        z=prior()
        m=np.zeros((4,len(ACTIONS),2))
        m[:2,ACTIONS.index(BELIEF)]=m[:2,ACTIONS.index(DIRECT)]=[-.2,.2]
        m[3,ACTIONS.index(DIRECT)]=[.2,-.2]
        a=np.array([[.1,-.1],[-.2,.2],[-.2,.2],[0.,0.]])
        h,clash=policy(z,dict(shift=m),a)
        np.testing.assert_array_equal(clash,[1,0,0,0])
        np.testing.assert_allclose(h[ACTUAL],[[0,0],[-.4,.4],[-.2,.2],[0,0]])
        np.testing.assert_array_equal(h[MUTE],m[:,ACTIONS.index(BELIEF)])
        np.testing.assert_array_equal(h[ONLY],a)
        np.testing.assert_array_equal(h[RAW][3],m[3,ACTIONS.index(DIRECT)])
        p=pack(z,h)
        self.assertEqual(p['shift'].shape,(4,7,2))
        self.assertTrue((p['net'][~p['active']]==0).all())

    def test_reader_same_without_direction(self):
        z=prior()
        n=len(DEFAULT)
        u=np.tile([-.5,.5],(4,n,1))
        v=np.tile([-.3,.3],(4,n,1))
        m=automatic(z,dict(shift=u),dict(shift=v))
        self.assertEqual(len(m),n*3)
        self.assertLessEqual(np.abs(np.stack(list(m.values()))).max(),MAXIMUM+1.e-10)

    def test_column_identity(self):
        self.assertEqual(listed(TURN,mainkey(TURN),(ACTUAL,BOTH)),mainkey(TURN).index(BOTH))
        for k in (ACTUAL,CONCEAL):
            labels=mainkey(VALID)
            self.assertEqual(labels[listed(VALID,labels,(k,BOTH))],action(k,BOTH))


if __name__=='__main__':unittest.main()

import unittest
from value_meetingread import (np,orders,tag,reshape,SPEC,TASKS)


class Read(unittest.TestCase):
    def test_change_same_index_other_source(self):
        d={'index':np.array([[[3],[3],[3]]]),'clock':np.array([[[5],[5],[6]]]),
           'source':np.array([[[0],[0],[2]]])}
        np.testing.assert_array_equal(orders(d),[[[False],[False],[True]]])
        t=TASKS[0]
        k=2*len(SPEC[t]['classes'])+2
        old={'key':np.array([['old']]),'match':np.array([[3]]),'stamp':np.array([[5]]),
             'news':np.array([[False]]),'rating':np.eye(k)[0][None,None,:]}
        d['query']=np.array([['q']])
        p=dict(claims=[{tag(2,0):'new'}],scores={'new':np.eye(k)[1]})
        h=reshape(t,old,d,p)
        np.testing.assert_equal(h['key'].ravel(),['old','old','new'])
        np.testing.assert_equal(h['rating'].argmax(-1).ravel(),[0,0,1])

    def test_never_remove(self):
        d={'index':np.array([[[5],[-1]]]),'source':np.array([[[0],[-1]]])}
        with self.assertRaises(AssertionError):orders(d)


if __name__=='__main__':unittest.main()

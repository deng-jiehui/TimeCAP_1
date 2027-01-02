import unittest
from value_cluereplay import (np,revise,book,VALID,ADAPT,MATCH,ACTUAL,KEEP,ONLY,RAW,SWAPS,CROSS,TEXT,
    TRACK,FACTORS,FIXED,AUTO,ARMS,ACTIONS,DEFAULT,CUSTOM,ARMS_TEXT,FIELD,PUBLIC,
    DECLINE,CONCEAL,TITLE,TITLE_ALL,MUTE,action,tag,BOTH,NO_GATE)
from value_clueplans import reserve,BASE,LIMIT


def scenario():
    n=5;k=2
    p=np.tile([.52,.48],(3,n,1))
    ids=dict(ids=np.arange(n),times=np.arange(n))
    z=dict(p=p,off=0*p,slope=0*p+1,pred=p.argmax(-1),ix=np.arange(n),**ids)
    a=np.array([1,1,1,0,1],bool)
    b=np.array([1,1,0,0,1],bool)
    h=np.array([1,0,1,1,1],bool)
    price=np.ones((n,len(BASE)));price[1,0]=0.
    r=reserve(a,b,np.full(n,True),price,price,np.ones(2))|ids
    names=(*AUTO,*CUSTOM,*ARMS[1:],*(action(u,w)for u in ('prose','hold_meter')for w in ARMS_TEXT))
    v=ids|dict(names=np.asarray(names),shift=np.zeros((n,len(names),k)),
      ask=a,buy=b,received=a,score=np.full((n,len(ARMS_TEXT)),'s'),p=p.mean(0),
      automatic=np.full((n,LIMIT),'a'),old_shift=np.zeros((n,LIMIT,k)))
    for who in ARMS:
        present=h if who==CONCEAL else a
        paid=b&present
        slots=np.tile(np.arange(len(ACTIONS)),(n,1))
        slots[~paid,4:]=-1
        v.update({who+'_status':np.where(present,np.where(paid,FIELD,PUBLIC),DECLINE),
           who+'_field':slots,who+'_hit':slots>=0,who+'_shift':np.zeros((n,len(ACTIONS),k))})
        v['score'][~present,ARMS_TEXT.index(tag(who,BOTH))]=''
    for name in (ACTUAL,ONLY,RAW,action('hold_meter',SWAPS[-1]),action('prose',SWAPS[-1])):
        v['shift'][a,names.index(name)]=[-.2,.2]
    return z,v,r,dict(hit=a[:,None],shift=np.zeros((n,1,k)))


class Replay(unittest.TestCase):
    def test_whole(self):
        z,v,r,h=scenario()
        x=book(z,v,r,h,VALID)
        ix=list(x['arms']).index
        np.testing.assert_array_equal(x['articles'][ix(ADAPT)],[1,0,1,0,1])
        np.testing.assert_array_equal(x['quantities'][ix(MATCH)],[1,0,0,0,1])
        np.testing.assert_array_equal(x['changed'][ix(CROSS[-1])],[1,0,1,0,1])
        np.testing.assert_array_equal(x['pred'][ix(TITLE)],z['pred'])
        np.testing.assert_array_equal(x['pred'][ix(NO_GATE)],x['pred'][ix(ADAPT)])
        self.assertTrue(np.array_equal(x['articles'][ix(KEEP)],x['articles'][ix(ADAPT)]))

    def test_retain(self):
        z,v,r,h=scenario()
        x=np.tile([-.2,.2],(5,1))
        q=revise(z,x,[0.,1.],np.full(5,True))
        np.testing.assert_array_equal(q['p'],z['p'])
        np.testing.assert_array_equal(q['pred'],z['pred'])

    def test_observations_do_not_change_slots(self):
        z,v,r,h=scenario()
        h['hit'][0,0]=False
        with self.assertRaises(AssertionError):book(z,v,r,h,VALID)


if __name__=='__main__':unittest.main()

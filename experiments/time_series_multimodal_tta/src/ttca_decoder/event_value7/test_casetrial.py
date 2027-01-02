import unittest
from value_casetrial import *

class Fixed(unittest.TestCase):
    def test_abstain(self):
        n=5;k=2
        z=dict(pred=np.zeros((3,n),int),p=np.broadcast_to([.65,.35],(3,n,k)).copy(),slope=np.ones((3,n,k)),off=np.zeros((3,n,k)))
        g=dict(x=np.array([[[-.5,.5]],[[-.5,.5]],[[-.5,.5]],[[0.,0.]],[[0.,0.]]]),current_record=np.array([[1],[1],[1],[1],[0]],bool),a=np.ones((1,2)),
             seen=np.array([[1],[1],[1],[0],[0]],bool),ready=np.array([[1],[1],[1],[0],[0]],bool),latest=np.ones((n,1),int),bill=np.ones((n,1),int),known=np.array([[1],[1],[1],[0],[0]])*K)
        x=np.array([0,-1,0,0,0])
        a,u,d=audit(z,x,g,SUBJECT,None)
        b,v,w=audit(z,x,g,REDACT,None)
        c,x1,y1=audit(z,x,g,SUBJECT,np.arange(n)<1)
        np.testing.assert_equal(z['p'],b['p']);assert x1['withheld']==1 and u['missing']==1 and u['incomplete']==1 and u['untaken']==1 and u['modified']==2


if __name__=='__main__':unittest.main()

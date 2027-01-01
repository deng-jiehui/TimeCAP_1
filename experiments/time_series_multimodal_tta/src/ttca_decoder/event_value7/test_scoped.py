"""Prospective phrase scoring and release clock checks."""
import unittest
from unittest.mock import patch
from datetime import date
import numpy as np
import value_boardtext as fed
import value_scoperead as sr
import value_exceptional as plan


class Scope(unittest.TestCase):
    def test_clock(self):
        issued=fed.instant('3/13/2021 3:00:00 PM')
        d=date(2021,3,13)
        self.assertEqual(fed.availability(issued,d,d),issued.timestamp()+3600)
        self.assertEqual(fed.availability(issued,d,date(2021,3,14)),
                         fed.instant('3/15/2021 12:00:00 AM').timestamp())
        self.assertEqual(fed.availability(issued,d,None),0)
        self.assertEqual(fed.availability(issued,date(2021,3,12),d),0)
        self.assertTrue(fed.confirmed(issued,'For release at 3:00 p.m. EST'))
        self.assertFalse(fed.confirmed(issued,'For release at 4:00 p.m. EDT'))
        self.assertFalse(fed.confirmed(issued,'For release at 3:00 p.m. EDT'))

    def test_text(self):
        h='<div id="article"><div class="heading"><div class="article__time">January 09, 2020</div>'
        h+='For release at 10:00 a.m. EST</div><div class="col-sm-8"><p>'+'Announcement. '*20
        h+='</p><div class="panel-attachments">Ignored content</div></div></div>'
        h+='<div id="lastUpdate">Last Update: January 10, 2020</div>'
        row=dict(publication='1/9/2020 10:00:00 AM',url='https://example.org/a',title='Activity',name='a',kind='press')
        flag,x=fed.extract(row,h.encode())
        self.assertEqual(flag,'later_update')
        self.assertNotIn('Ignored content',x['body'])
        self.assertEqual(x['ts'],int(fed.instant('1/11/2020 12:00:00 AM').timestamp()))
        flag,x=fed.extract(row,h.replace('10:00','11:00').encode())
        self.assertEqual((flag,x),('conflict',None))

    def test_scope(self):
        docs=[np.array([1,2]),np.array([2,3]),np.array([],int)]
        meta={'family':np.array(['','zone','news','statement'])}
        with patch.object(plan,'visible',return_value=docs),patch.object(plan,'details',return_value=meta):
            view=list(plan.local('anonymous',{}))
            np.testing.assert_array_equal(view[0],[1])
            np.testing.assert_array_equal(view[1],[2,3])
            self.assertEqual(view[2].size,0)
            np.testing.assert_array_equal(list(plan.local('anonymous',{},broad=True))[0],[1,2])

    def test_freshness(self):
        n=16
        z=dict(p=np.full((3,n,2),.5),times=np.arange(n)*86400,
               start=np.arange(n)*86400,end=(np.arange(n)+1)*86400)
        yes=np.arange(n)%2
        h=dict(context=sr.controls(z),p=z['p'][0],y=yes)
        x=np.column_stack((yes,1-yes,np.ones(n)))
        u,v,w=sr.innovation(h,z,x,x,0,1,np.ones(n,bool))
        self.assertGreater(v[0],0.)
        self.assertLess(v[1],0.)
        self.assertEqual(v[2],0.)
        self.assertTrue(np.all(u[x==0]==0.))
        altered=x.copy();altered[-1]=1-altered[-1]
        alt,s,t=sr.innovation(h,z,x,altered,0,1,np.ones(n,bool))
        np.testing.assert_array_equal(s,v)
        np.testing.assert_array_equal(w,t)
        np.testing.assert_array_equal(u[:-1],alt[:-1])


if __name__=='__main__':unittest.main()

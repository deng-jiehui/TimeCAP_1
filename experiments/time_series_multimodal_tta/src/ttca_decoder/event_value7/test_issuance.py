"""Unit tests with glyphs and small arrays only. No outcome data are accessed by these fixtures."""
from value_footprint import np,coverage,FLOORS
from value_imprint import digits,DIGITS,stamps,decode
from value_challenge import request
from value_areal import address,DAY
from datetime import datetime,timezone
from unittest.mock import patch
import unittest


class Issued(unittest.TestCase):
    def test_print(self):
        a=[]
        for digits_ in DIGITS:
            x=np.array(list(bytes.fromhex(digits_)),np.uint8)
            a.append(np.unpackbits(x[:,None],axis=1)[:,2:])
        image=np.concatenate(a,axis=1)
        self.assertEqual(digits(image,0,10),'0123456789')
        self.assertEqual(digits(image,24,4),'4567')
        self.assertEqual(digits(np.zeros((9,6),np.uint8),0,1),'?')

    def test_bounds(self):
        start=int(datetime(2014,8,11,tzinfo=timezone.utc).timestamp())
        self.assertTrue(address(start,1).endswith('/20140810/fill_94qwbg_2014081018.gif'))
        self.assertTrue(address(start,2).endswith('/20140809/fill_98qwbg_2014080918.gif'))
        with self.assertRaises(AssertionError):address(start-1,1)
        printed=[('11','2014','mo','a'),('12','2014','tu','a'),('10','2014','su','a')]
        glyphs={'mo':'Mon','tu':'Tue','su':'Sun','a':'Aug'}
        rgb=np.zeros((562,750,3),np.uint8)
        def check(hour,dd=start,library=glyphs):
            with patch('value_imprint.header',return_value=True),patch('value_imprint.digits',return_value=hour),\
                  patch('value_imprint.dayline',side_effect=printed):
                return decode(rgb,dd,1,library)
        self.assertEqual(check('1800'),start-6*3600)
        self.assertIsNone(check('2130'))
        self.assertIsNone(check('21?0'))
        self.assertIsNone(check('1759',start+DAY))
        self.assertIsNone(check('1759',library=dict(glyphs,a='Dec')))

    def test_obscured(self):
        colors=np.array([[255,255,255],[12,13,14]])
        yy,xx=np.mgrid[:3,:3]
        small=dict(city=(yy,xx,[xx>=0]))
        with patch('value_footprint.patches',return_value=small):
            img=np.full((3,3,3),255,np.uint8)
            img[0]=colors[1]
            img[1]=0
            # The black row is missing, not a row of forecast zeros.
            np.testing.assert_allclose(coverage(img,colors),[[.5,0.,0.,0.]])
            img[2]=0
            self.assertIsNone(coverage(img,colors))

    def test_challenger(self):
        x,n=request('known','record',['rise','stable'],'normal')
        y,m=request('known','record',['rise','stable'],'swap')
        self.assertEqual(n,m)
        self.assertEqual(y,x.replace('rise','placeholder').replace('stable','rise').replace('placeholder','stable'))


if __name__=='__main__':unittest.main()

import unittest
from value_zonebook import date,periods,requested,inspect,entries,zipfile,io


class TestArea(unittest.TestCase):
    def setUp(self):
        self.a=date(2013,4,13);self.b=date(2013,4,27)

    def archive(self,names):
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w')as z:
            for n in names:z.writestr(n,'forecast')
        return b.getvalue()

    def test_prior(self):
        data=self.archive(['AFMHGX_201304131953.txt','AFMHGX_201304270000.txt'])
        self.assertEqual(inspect(data,'HGX',self.a,self.b)['files'],1)
        self.assertEqual(inspect(self.archive([]),'MTR',self.a,self.b)['files'],0)
        with self.assertRaises(ValueError):list(entries(data,'MTR',self.a,self.b))
        self.assertIn('pil=AFMHGX',requested('HGX',self.a,self.b))

    def test_span(self):
        r=list(periods(self.a,self.b,5))
        self.assertEqual(len(r),3)
        self.assertEqual(sum((y-x).days for x,y in r),14)
        self.assertEqual(r[0][1],r[1][0])

    def test_no_future(self):
        with self.assertRaises(ValueError):
            inspect(self.archive(['AFMHGX_201304270001.txt']),'HGX',self.a,self.b)


if __name__=='__main__':unittest.main()

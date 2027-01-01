import unittest
from value_weathercodes import state,split,extract,date_clock,WAIT,HOUR,np
from value_vicinity import average,prints,price_vector
from value_settlements import clock,LAG
from datetime import datetime,timezone


class IncomingReports(unittest.TestCase):
    def test_origin(self):
        message='KOAK 020105Z 03005KT 1 1/2SM -SHRA BR BKN025 12/10 A3000'
        sample=('OAK','2013-03-02 01:05')
        self.assertEqual(state(*sample,message),'original')
        self.assertEqual(state(*sample,message+' IEM_GHCNH'),'reconstruction')
        self.assertEqual(state(*sample,message+' COR'),'correction')
        self.assertEqual(state(*sample,message.replace('0105','0501')),'clock')
        self.assertEqual(state(*sample,message.replace('KOAK','KNYC')),'station')
        r=split(message)
        self.assertEqual(r[:12],(1,1,0,1,0,1,0,1.5,25,12,2,3000))
        self.assertAlmostEqual(r[-2],-2.5)
        self.assertEqual(split('KABC 032355Z 00000KT 10SM CLR M05/M11 A3031 RMK RA')[0],False)
        self.assertEqual(split('KABC 032355Z 00000KT 10SM CLR M05/M11 A3031 RMK RA')[10],6.)

    def test_time(self):
        cutoff=date_clock('2013-03-02 02:00')
        rows=[]
        for j,mins in enumerate([20,30,31,35,35,90,91]):
            when=datetime.fromtimestamp(cutoff-mins*60,timezone.utc)
            rows.append((j,(when.strftime('%Y-%m-%d %H:%M'),when.strftime('KOAK %d%H%MZ 00000KT 10SM CLR'))))
        pack,counts=extract('OAK',rows,np.array([cutoff]))
        self.assertEqual(counts['ambiguous'],2)
        self.assertEqual(pack['count'][0,0],2)
        self.assertEqual(pack['row'][0,0],2)
        self.assertEqual(pack['row'][0,1],6)
        self.assertTrue(np.all(pack['stamp']<cutoff-WAIT))
        self.assertTrue(np.isnan(pack['x'][0,2]).all())

    def test_empty_and_aggregation(self):
        x=np.array([[[1.,np.nan],[3.,np.nan]],[[np.nan,9.],[1.,7.]]])
        np.testing.assert_equal(average(x),np.array([[2.,np.nan],[1.,8.]]))
        u,d=extract('ABC',[],np.array([HOUR]))
        self.assertFalse(u['stamp'].any())
        self.assertTrue(np.isnan(u['x']).all())

    def test_day(self):
        tick=clock('2021-10-01')+LAG
        self.assertGreater(tick,clock('2021-10-01 21:00'))
        first=dict(admit=True,volume=10.,previous=150.,price=180.,first=162.,high=202.,low=150.,
            interest=20.,close=175.,dividend=None,rate=None,issued=tick)
        other=first|dict(previous=99.,volume=9.)
        answer=prints([other,first,first|dict(volume=101.,admit=False)])
        self.assertEqual(len(answer),1)
        self.assertAlmostEqual(price_vector(answer[0])[0],100*np.log(1.2))
        self.assertTrue(np.isnan(price_vector(answer[0])[-1]))

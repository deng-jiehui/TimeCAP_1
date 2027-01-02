import unittest
import numpy as np
import value_replytopic as a
import value_replymatch as b


class ResolvedSubject(unittest.TestCase):
    def rules(self):
        records=[('wpc_KJFK',b.ISSUED,'KJFK','0.25 inch threshold reached'),
           ('wpc_KJFK',b.ISSUED,'KJFK','0.50 inch signed log distance km'),
           ('asos_KJFK',b.OBSERVED,'KJFK','latest dew point depression F'),
           ('CLIHOU_HOUSTON',b.TAG,'HOUSTON','recorded rain excluding light'),
           ('sgx_nk',b.DERIVATIVE,'SGX NK','open interest log change'),
           ('us_SPY',b.ASSET,'SPY','log volume')]
        return [b.atoms(dict(key=r,kind=k,instrument=i),h)for r,k,i,h in records]

    def claim(self,topic,words=None):
        return b.choose(self.rules(),b.tokens(topic),None if words is None else b.tokens(words))[0]

    def test_scale(self):
        self.assertEqual(self.claim('WPC KJFK 0.250 inches threshold reached'),0)
        self.assertEqual(self.claim('KJFK WPC 0.5 inch signed log distance km'),1)
        self.assertEqual(self.claim('KJFK WPC 0.5 inch distance km'),-1)
        self.assertEqual(self.claim('KJFK WPC 0.5 inch threshold reached'),-1)
        self.assertEqual(self.claim('KJFK WPC 0.25 inch threshold not reached'),-1)
        self.assertEqual(self.claim('KJFK WPC 0.25 inch threshold reached over next 6 hours'),-1)

    def test_time(self):
        self.assertEqual(self.claim('SGX Nikkei 225 futures open interest log change'),4)
        self.assertEqual(self.claim('SGX NK open interest log change over next hour'),-1)
        self.assertEqual(self.claim('SGX NK open interest log change last 30 minutes'),-1)
        self.assertEqual(self.claim('CLIHOU Houston recorded rain excluding light'),3)
        self.assertEqual(self.claim('CLIHOU Houston recorded rain excluding light past 24 hours'),-1)

    def test_alteration(self):
        p='ASOS KJFK latest dew point depression F'
        self.assertEqual(self.claim(p),2)
        self.assertEqual(self.claim(p.replace('KJFK','KEWR'),p),-1)
        self.assertEqual(self.claim(p,'SPY log volume'),-1)
        self.assertEqual(self.claim('SPY log volume ratio','SPY log volume'),-1)
        self.assertEqual(self.claim('KJFK latest dewpoint depression',p),2)
        self.assertEqual(self.claim('S&P 500 futures log volume','SPY log volume'),-1)
        self.assertEqual(self.claim('WPC KJFK 0.25 inch threshold reached',
                   'KJFK WPC 0.5 inch signed log distance km'),-1)

    def test_ambiguity(self):
        p=b.tokens('SPY log volume')
        self.assertEqual(b.choose([(p,p),(p,p)],p),(-1,b.MULTIPLE))

    def test_no_charge_yield(self):
        u={k:np.arange(1.,7.).reshape(3,2)for k in b.FEATURES}
        u['shift']=np.stack([u['shift']]*3,-1)
        h=b.realized(u,np.array([-1,1,0]))
        self.assertEqual(h['net'].tolist(),[0.,4.,5.])
        self.assertEqual(h['shift'][:,2].tolist(),[0.,4.,5.])

    def test_summary(self):
        v=[dict(kind='K',column='a'),dict(kind='K',column='a'),dict(kind='K',column='b')]
        self.assertEqual(a.diverse(v,[1,0,2],2),[1,2])
        self.assertEqual(a.diverse(v,[1,0,2],1),[1])


if __name__=='__main__':unittest.main()

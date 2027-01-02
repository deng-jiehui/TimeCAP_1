import unittest
from value_airedwords import (np,Counter,defaultdict,gzip,DAY,HALF,WAIT,LATE,DELAY,BINS,RULES,
    view,calendar,span,date,archive,verify,decode,join,delivery,pack_rows)

K='KGO'
DATE=16800*DAY


class BroadcastTime(unittest.TestCase):
    def test_endpoint(self):
        for cut in [DATE,DATE+WAIT,DATE+WAIT+1,DATE+48617]:
            for rule in RULES:
                a,b=view(cut,rule)
                self.assertEqual(b-a,DAY)
                self.assertEqual(a%HALF,0)
                m=delivery(cut,rule,list(range(a,b,HALF)))
                self.assertEqual(m['coverage'],2**BINS-1)
                self.assertLess(m['latest'],cut)
                self.assertGreaterEqual(m['latest']+(DAY if rule=='indexed'else HALF),cut)
        self.assertEqual(view(DATE,'indexed')[-1],DATE-4*DAY)
        self.assertEqual(view(DATE+1,'indexed')[-1],DATE-LATE)

    def test_illegal_inclusion(self):
        a,b=view(DATE,'aired')
        with self.assertRaises(AssertionError):delivery(DATE,'aired',[b])
        with self.assertRaises(AssertionError):delivery(DATE,'aired',[a-1])
        self.assertEqual(delivery(DATE,'slow',[])['latest'],0)

    def test_utc_and_duplicates(self):
        d=(date(DATE)+'\tKGO\t').encode()
        err=Counter()
        rows=decode(d+b'0000\tstock\t7\n'+d+b'0000\tstock\t7\n'+d+b'0030\tstorm\t2\n'+
            d+b'2500\tsky\t3\n'+d+b'0200\t000\t20\n',K,DATE,err)
        self.assertEqual(rows[0],{})
        self.assertEqual(rows[1],{'storm':2})
        self.assertEqual(err['stamp'],1)
        self.assertEqual(err['dropped_blocks'],1)

    def test_posting(self):
        tokens,m=pack_rows([Counter({'rain':4,'19':1}),Counter(),Counter({'rain':2,'drive':3})])
        np.testing.assert_equal(tokens,['rain','drive'])
        np.testing.assert_equal(m.toarray(),[[4,0],[0,0],[2,3]])

    def test_source_binding(self):
        f=archive(K,DATE)
        line=(date(DATE)+'\tKGO\t0000\ttopic\t3\n').encode()
        self.assertEqual(len(verify(gzip.compress(line),f,K)),64)
        with self.assertRaises(ValueError):verify(gzip.compress(line),f,'CNN')
        with self.assertRaises(ValueError):verify(gzip.compress(line),archive(K,DATE-DAY),K)

    def test_no_crossing_days(self):
        def source(day):
            return [Counter({'hour':1,'last':int(k==BINS-1),'current':int(day==DATE)})for k in range(BINS)]
        cuts=[DATE,DATE+HALF*12+WAIT+1]
        a=defaultdict(list)
        rows=list(join(cuts,source,a))
        assert len(rows)==len(RULES)*2
        for j,row in enumerate(rows):
            self.assertEqual(row['hour'],BINS)
            self.assertEqual(row['last'],1)
            self.assertEqual(a['count'][j],BINS)
            self.assertEqual(row['current'],12 if a['rule'][j]=='aired'and a['clock'][j]!=DATE else 0)

    def test_missing_not_imputed(self):
        cuts=[DATE,DATE+3600];plan,_=span(cuts)
        trace=defaultdict(list)
        rows=list(join(cuts,lambda day:[None]*BINS,trace))
        self.assertEqual(len(rows),len(RULES)*len(cuts))
        self.assertFalse(sum(trace['count']))
        self.assertFalse(sum(trace['latest']))


if __name__=='__main__':unittest.main()

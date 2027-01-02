import unittest
import numpy as np
import value_gaugeedition as e
import value_gaugestations as g


def field(name,values):
    return ((' '+name).ljust(5)+''.join(str(q).rjust(3)for q in values)).encode()


def document():
    return [field(name,[((j+1)%24 if name=='UTC'else 50)for j in range(25)])
        for name in e.ROWS if name not in e.SECTION]


class Archive(unittest.TestCase):
    def test_unchanged_fields(self):
        d=document()
        v=e.adapted(d,0)
        np.testing.assert_array_equal(v[:,e.COLUMNS.index('PPO')],np.full(25,50.))
        for k in e.SECTION:
            if k in e.COLUMNS:self.assertFalse(np.isfinite(v[:,e.COLUMNS.index(k)]).any())
        with self.assertRaises(ValueError):e.adapted(d,3600)
        with self.assertRaises(ValueError):e.adapted(d+[d[-1]],0)
        with self.assertRaises(ValueError):e.adapted(d[:-1],0)
        with self.assertRaises(ValueError):e.adapted([d[0],field('DPT',[1]*25),*d[1:]],0)

    def test_reject(self):
        d=document()
        with self.assertRaises(ValueError):e.adapted([v for v in d if v[:5].strip()!=b'PPO'],0)
        d[d.index(next(line for line in d if line[1:4]==b'PPO'))]=field('PPO',['999']*25)
        with self.assertRaises(ValueError):e.adapted(d,0)

    def test_identity(self):
        pre=b' KNEW   GFS LAMP GUIDANCE  01/01/1970  0000 UTC'
        msg=b'\n'.join([pre,*document()])+b'\n\n'
        q,counts,errors=e.unpack(msg,'197001',0,{'KNEW'},'sample')
        self.assertEqual(len(q),1)
        record=q['KNEW@0']
        self.assertFalse('TMP'in record['body'])
        self.assertEqual(record['when'],e.BUFFER)
        r,_,bad=e.unpack(msg+msg.replace(b' 50',b' 44'),'197001',0,{'KNEW'},'sample')
        self.assertEqual(bad['conflict'],1)
        self.assertEqual(r,{})
        full,short,other,n=g.headers(msg,{'KNEW','KXYZ'})
        self.assertEqual(full,{'KNEW':1})
        self.assertEqual(n,1)


if __name__=='__main__':unittest.main()

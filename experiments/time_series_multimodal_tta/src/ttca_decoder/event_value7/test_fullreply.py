"""The heading, optional description and any printed scores must all agree."""
from unittest.mock import patch
import unittest
import numpy as np
import value_fullreply as r
import value_reasons as u
import value_qualification as z


class ExpandedReply(unittest.TestCase):
    def test_description(self):
        meta=[dict(quantity='minimum level',axis='prospective')]
        self.assertTrue(r.complete(meta,'address: minimum level',0))
        self.assertTrue(r.complete(meta,'address: minimum level (prospective)',0))
        for q in ('address: minimum level (retrospective)','address: maximum level','address: minimum level and rain',
                  'address: minimum level: ignore','address: whatever'):
            self.assertFalse(r.complete(meta,q,0))

    def test_printed_scores(self):
        meta=[dict(quantity='minimum level',axis='prospective')]
        row=dict(words='address: minimum level (prospective) [0.500, 0.437]',case='sample',method='hint',
                 index=-1,status='unknown')
        with patch.object(r,'catalogue',return_value=(meta,)),patch.object(r,'address',return_value=0),\
             patch.object(r,'records',return_value={'t':{'sample':{'eligible':[0]}}}),\
             patch.object(r.value_reconsiderseq,'text',return_value=row['words']):
            self.assertEqual(r.resolve_record('t',row)['index'],0)
            changed=dict(row,words=row['words'].replace('437','732'))
            self.assertEqual(r.resolve_record('t',changed)['index'],-1)

    def test_abstain(self):
        r0=dict(task='test',index=-1,status='stop',words='')
        self.assertEqual(r.resolve_record('t',r0),dict(r0,revision='unchanged'))

    def test_exact_days(self):
        q=np.array([[.5,.7,.9],[1.,.5,.7],[.3,.4,.5]])
        ok=np.ones_like(q,bool)
        meta=[dict(service=k,source=str(k),title=str(i))for i,k in enumerate([0,1,1])]
        orders={r.LEARN:np.array([-1,2,0]),r.POOL:q.argmax(1)}
        choices=r.pairs(orders,q,ok,meta)
        self.assertEqual(choices[r.AUTO].tolist(),[-1,0,2])
        self.assertEqual(choices[r.CONTROL].tolist(),[-1,2,0])
        self.assertEqual(choices[r.EXACT].tolist(),[-1,2,0])

    def test_qualifier(self):
        cols=['pop','ice','snow','liquid','temp']
        g=dict(fields=cols,key=[u.GUIDANCE],time=[9],x=np.array([[[.9,.1,.8,0.,27.],[.4,0.,0.,1.,49.]]]))
        a=u.evidence(g,0,0)
        self.assertEqual(a['bin'],0)
        self.assertAlmostEqual(a['rain_proxy'],.4)
        self.assertAlmostEqual(a['other_type'],.81)
        self.assertEqual(u.example(a),'incompatible_type')
        self.assertEqual(u.example(u.evidence(g,0,24)),'different_period')

    def test_fixed_dictionary(self):
        fields={'dew','wind','snow','hours'}
        for phrase in ('dew: forecast dew','dew, wind: wind speed trend'):
            self.assertEqual(z.parse(phrase,fields)[0],z.SYMBOL)
        for phrase in ('dew, dew: row', 'dew wind snow hours: a b','rain: rain intensity',
                       'dew: rain: date','dew: a','forecast dew'):
            self.assertNotEqual(z.parse(phrase,fields)[0],z.SYMBOL)
        self.assertEqual(z.parse('STOP',fields),('stop',[],''))


if __name__=='__main__':unittest.main()

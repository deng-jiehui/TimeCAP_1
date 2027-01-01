"""End-to-end constraints on a single issued passage with no access to training labels."""
from value_broadsheet import verify,digest,signature
from value_extract import terminal,hourly,statement,health,observations
from unittest.mock import patch
import unittest


class Edition(unittest.TestCase):
    def test_one_selected_passage(self):
        body='another\ntext'
        doc=dict(ts=80,body=body,ranges=[[0,7],[8,12]])
        view=dict(id='u',items=['k'])
        args={'main':('search','test')}
        hit=dict(article='k',published=80,passage=1,body=signature('text'),status='search')
        row=dict(id='u',queries=digest(args),hits={'main':hit})
        db=dict(docs={'k':doc})
        with patch('value_broadsheet.validate',return_value=True):
            verify(db,view,row,args)
            hit['passage']=0
            with self.assertRaises(AssertionError):verify(db,view,row,args)
            hit['passage']=1
            with self.assertRaises(AssertionError):verify(db,dict(view,items=[]),row,args)
            with self.assertRaises(AssertionError):verify(db,view,row,{'main':('stop','')})

    def test_hourly(self):
        text='pressure: 3 7 - 6 - -'+' 4'*18+'\nignored: 3 4 -'
        x=hourly(text)
        self.assertEqual(x['pressure mentions'],21)
        self.assertAlmostEqual(x['pressure average 0-6'],16./3.)
        self.assertNotIn('ignored last',x)
        self.assertFalse(hourly('ignored: '+'- '*24))

    def test_codes(self):
        text='09-01 10:00 to 09-01 11:00 UTC Forecast FM011000 06004KT -RA BKN009 [light rain]'
        x=terminal(text)
        self.assertEqual(x['rain in issued groups'],1)
        self.assertEqual(x['light in last group'],1)
        self.assertEqual(x['cloud base BKN in hundreds of feet'],9)
        self.assertEqual(terminal(text.replace('-RA','SKC'))['rain in issued groups'],0)
        self.assertEqual(terminal('Rain possible'),{})
        q=statement('precipitation probability (%) 5, precipitation amount (inch) .12.')
        self.assertEqual(q['explicit amount min'],.12)
        self.assertEqual(q['explicit probability last'],5)

    def test_clinical_context(self):
        body='Clinical laboratories. Positive specimens (%) 123 (12.4%)'
        d=dict(body=body,ts=25,content=signature(body))
        vals=observations(d)
        self.assertTrue(vals)
        archive={'k':dict(available=25,content=d['content'],measurements=vals)}
        with patch('value_extract.weekly',return_value=archive):
            self.assertTrue(health('k',d,0,len(body)))
            self.assertFalse(health('k',d,body.index('Positive'),len(body)))
            self.assertFalse(health('k',d,0,len(body)-3))


if __name__=='__main__':unittest.main()

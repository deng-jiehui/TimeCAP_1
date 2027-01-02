import unittest
from value_pageparts import originals,norm,same_page,block,classify,distinct,split
from value_pageaudit import occurrences


class Pages(unittest.TestCase):
    def setUp(self):
        self.one=['Outlet One','New capacity held up by port conditions',
            'Several suppliers faced a further wait for the parts that were ordered from abroad.']
        self.two=['Town Record','Supply of chemicals is on the rise',
            'The new delivery schedule contributed to additional output from the local manufacturers.']
        self.doc=dict(uid='p',when=110,signature='a',source='backup',url='p0',row=11,times={},
           lines=self.one+self.two,title='New statistics on public transport on Friday',desc='')

    def test_cards_only(self):
        s=split(self.doc)
        self.assertEqual(s['shape'],'bundle')
        self.assertFalse(s['verified'])
        self.assertEqual(s['text'],'')
        self.assertEqual([v['source']for v in s['items']],['Outlet One','Town Record'])

    def test_summary_first(self):
        lead='The company released its third quarter report following the close of trade on Wednesday.'
        v=self.doc|dict(desc=lead,lines=['In this article:',lead]+self.one+self.two)
        x=split(v)
        self.assertTrue(x['verified'])
        self.assertEqual(x['text'],lead)
        self.assertEqual(len(x['items']),2)

    def test_ambiguous(self):
        self.assertEqual(block(self.one),0)
        self.assertFalse(split(self.doc|dict(lines=self.one))['verified'])

    def test_recapture(self):
        x=split(self.doc)
        y=split(self.doc|dict(when=140,uid='y',lines=self.two+self.one))
        rows=list(distinct([y,x]))
        self.assertEqual([r['stamp']for r in rows],[110,140])
        self.assertTrue(all(k['first']for k in rows[0]['items']))
        self.assertFalse(any(k['first']for k in rows[1]['items']))
        self.assertEqual(rows[0]['items'][0]['ref'],rows[1]['items'][1]['prior'])

    def test_separate_items(self):
        terms=['parts','output']
        self.assertEqual(occurrences([self.one[2],self.two[2]],terms,'parts')[0],0)
        self.assertEqual(occurrences([self.one[2]+' '+self.two[2]],terms,'parts')[:3],(1,0,0))
        self.assertEqual(occurrences(['The supply of replacement parts helped to increase output.'],terms,'parts')[:3],(1,1,1))


if __name__=='__main__':unittest.main()

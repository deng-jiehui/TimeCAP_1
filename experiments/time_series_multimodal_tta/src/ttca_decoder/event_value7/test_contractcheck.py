import unittest
from value_contractcheck import material,POINTS,VERTICAL,bind,READY,groups,pairs


class Agreement(unittest.TestCase):
    def setUp(self):
        instrument='SPY ETF vertical spread at +/-1% of contemporaneous underlying price'
        self.label=instrument+' median Call minus put spread ratio'
        self.field=dict(topic=self.label,instrument=instrument,kind=VERTICAL)
        self.observation=dict(topic='SAN JOSE AIRPORT-SANTA CLARA CA peak Drizzle or sprinkles',
                      instrument='SAN JOSE AIRPORT-SANTA CLARA CA',kind=POINTS)

    def test_stopwords(self):
        self.assertEqual(material(self.label.replace(' of ', ' '),self.field),'canonical')
        for token in ('+1%','-1%','0.5%','+/-0.5%'):
            self.assertEqual(material(self.label.replace('+/-1%',token),self.field),'strike')

    def test_partial(self):
        self.assertEqual(material(self.field['instrument'],self.field),'unspecified')

    def test_site(self):
        for q in ('SFO airport peak drizzle','San Francisco airport drizzle'):
            self.assertEqual(material(q,self.observation),'site')
        self.assertEqual(material('San Jose airport peak drizzle',self.observation),'')
        self.assertEqual(material('San Jose airport temperature',self.observation),'field')
        self.assertEqual(material('GFS San Jose airport peak drizzle',self.observation),'product')

    def test_keyword_loss(self):
        direct=dict(query=self.label.replace(' of ', ' '),status=READY,yes=False,term=0,reason='proxy')
        words=dict(direct,query='SPY ETF vertical spread ratio',yes=True)
        q,v=bind(direct,words,[self.field])
        self.assertTrue(q['yes'] and v['yes'])
        self.assertEqual(v['binding'],'kept_canonical')
        self.assertEqual(v['query'],direct['query'])
        self.assertEqual(len(pairs(groups())),14)


if __name__=='__main__':unittest.main()

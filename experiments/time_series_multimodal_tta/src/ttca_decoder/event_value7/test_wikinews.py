"""The archive records the revision a reader could have seen, excluding even later same-day edits."""
import unittest
from datetime import datetime,timezone
from value_wikiclock import DELAY,page,params,decode,digest
from value_wikinews import parse,clean,url

T=int(datetime(2020,3,10,0,0,tzinfo=timezone.utc).timestamp())


def raw(cut,body):
    d=page(cut)
    r=dict(revid=11,parentid=7,timestamp=d['start'],slots=dict(main=dict(content=body)))
    return dict(query=dict(pages=[dict(title=d['title'],pageid=3,revisions=[r])]))


def sample(b):return parse(T,decode(T,raw(T,b)))


class News(unittest.TestCase):
    def test_cutoff(self):
        d=params(T)
        self.assertEqual(d['titles'],'Portal:Current events/2020 March 9')
        self.assertEqual(d['rvstart'],'2020-03-09T22:59:59Z')
        self.assertEqual(d['rvdir'],'older')
        self.assertNotIn('redirects',d)
        r=raw(T,'Some report')
        h=decode(T,r)
        self.assertEqual(h['ready'],T-1)
        self.assertEqual(h['timestamp']+DELAY,T-1)
        self.assertEqual(h['sha'],digest('Some report'))
        self.assertIn('oldid=11',h['source'])
        r['query']['pages'][0]['revisions'][0]['timestamp']='2020-03-09T23:00:00Z'
        with self.assertRaises(AssertionError):decode(T,r)

    def test_early(self):
        d=raw(T,'today')
        r=d['query']['pages'][0]
        r['title']='A different page'
        with self.assertRaises(AssertionError):decode(T,d)
        r['title']=page(T)['title']
        r['revisions']=[]
        self.assertEqual(decode(T,d)['status'],'no_snapshot')
        with self.assertRaises(ValueError):decode(T,dict(error=dict(code='maxlag')))
        self.assertEqual(decode(T,raw(T,''))['status'],'withheld')
        self.assertEqual(parse(T,dict(status='no_snapshot')),([],dict(missing=1)))

    def test_isolate(self):
        text='\n'.join(['<!-- *Hidden item -->',';Trade','*[[Price adjustment]]',
            '**[[XYZ|Producer]] raises daily price of steel. [https://example.org/steel (report)]',
            '**The board schedules an evening meeting. [https://example.com/new 2]',
            "*[[South port]]", "**The reconstruction project is announced. [//example.net/test]",
            "'''Policy'''", "*Lawmakers give notice of the vote. [https://example.org/ (source)]"])
        a,d=sample(text)
        self.assertEqual(d['no_reference'],2)
        self.assertEqual(len(a),4)
        self.assertEqual(a[0]['body'],'Producer raises daily price of steel.')
        self.assertEqual(a[0]['subject'],'Trade / Price adjustment')
        self.assertEqual(a[1]['subject'],a[0]['subject'])
        self.assertNotIn('steel',a[1]['body'])
        self.assertEqual(a[2]['links'],['https://example.net/test'])
        self.assertEqual(a[-1]['subject'],'Policy')
        self.assertEqual(a[2]['subject'],'Trade / South port')

    def test_invalid(self):
        b='*This example uses a valid reported fact. [https://example.org/a (News)]'
        a,d=sample('\n'.join([b,b,'*Link to an {{unresolved}} amount [https://example.com/v (v)]']))
        self.assertEqual(len(a),1)
        self.assertEqual(d['unclean'],1)
        self.assertEqual(d['duplicate'],1)
        self.assertFalse(url('mailto:name@example.com'))
        self.assertFalse(url('https://reader@example.com'))
        self.assertFalse(url('javascript:alert()'))
        self.assertEqual(clean('[[News|Events]] &amp; [[media]]'), 'Events & media')


if __name__=='__main__':unittest.main()

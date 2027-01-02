import unittest
from value_meetingshelf import entry,source,listings,pdf_link


class Collect(unittest.TestCase):
    def test_public_time_is_not_meeting_date(self):
        html=b'<table><tr><td>May 1, 2020</td><td><a href="g200410.htm">April 10</a></td></tr></table>'
        rows=listings('minutes',2020,html)
        self.assertEqual(rows[0]['listed'],'2020-05-01')
        self.assertIn('g200410.htm',rows[0]['link'])

    def test_do_not_take_references(self):
        base=source('speech',2020)
        html=(b'<a href="data/x1.pdf">Text [PDF 123KB]</a>'
              b'<a href="data/x2.pdf">Figures [PDF 111KB]</a>'
              b'<a href="https://elsewhere.example/paper.pdf">Smith (Full Text) [PDF 7KB]</a>')
        self.assertTrue(pdf_link(base,html).endswith('/data/x1.pdf'))
        with self.assertRaises(ValueError):pdf_link(base,html+b'<a href="b.pdf">Full Text [PDF 103KB]</a>')

    def test_host(self):
        with self.assertRaises(ValueError):entry(source('speech',2020),'https://example.com/foo.pdf')
        with self.assertRaises(ValueError):entry(source('opinion',2019),'/en/data/b.pdf')


if __name__=='__main__':unittest.main()

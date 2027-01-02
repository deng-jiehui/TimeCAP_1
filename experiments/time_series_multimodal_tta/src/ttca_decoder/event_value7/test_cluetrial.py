import unittest
from value_cluetrial import (assemble,ACTUAL,CONCEAL,PLACEBO,INDEPENDENT,FIELD,PUBLIC,DECLINE,
    SWAPS,ARMS_TEXT,NEW_TOPIC,NEW_WORD,tag,BOTH,TOPIC,QUOTE,query)


def example():
    return {k:dict(topic='subject '+k,phrase='clue '+k,status=FIELD if i%2 else PUBLIC)
             for i,k in enumerate((ACTUAL,CONCEAL,PLACEBO,INDEPENDENT))}


class Tests(unittest.TestCase):
    def test_crossing(self):
        q=assemble(example())
        self.assertEqual(len(q),10)
        self.assertEqual(tuple(q),ARMS_TEXT)
        for key,a,b in zip(SWAPS,[CONCEAL,ACTUAL,CONCEAL,ACTUAL],[CONCEAL,CONCEAL,ACTUAL,ACTUAL]):
            self.assertEqual(q[key],query('subject '+a+'. clue '+b))
        self.assertEqual(q[tag(ACTUAL,TOPIC)],query('subject '+ACTUAL))
        self.assertEqual(q[tag(ACTUAL,QUOTE)],query('clue '+ACTUAL))

    def test_omit_unavailable(self):
        for status in (DECLINE,'copy','length','malformed'):
            a=example()
            a[ACTUAL]={'status':status}
            q=assemble(a)
            self.assertFalse(q[NEW_WORD]or q[NEW_TOPIC]or q[tag(ACTUAL,BOTH)])
            self.assertTrue(q[tag(CONCEAL,BOTH)])
            self.assertEqual(sum(bool(s)for s in q.values()),5)

    def test_repeated_words_not_dropped_after_assignment(self):
        a=example()
        a[CONCEAL]['phrase']=a[ACTUAL]['topic']
        self.assertEqual(assemble(a)[NEW_TOPIC],query('subject '+ACTUAL+'. subject '+ACTUAL))


if __name__=='__main__':unittest.main()

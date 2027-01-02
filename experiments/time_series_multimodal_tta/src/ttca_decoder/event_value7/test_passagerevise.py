import unittest
from value_publicationplan import (PAID,HIDDEN,MOVED,TOPIC,TEXT,TASKS,FACTOR,NO_WORD,BOTH,
    FIRST,history,configure,TITLE,CONSTANT,LOCKED,NO_TOPIC)
from unittest.mock import patch


class PromptTests(unittest.TestCase):
    def test_only_value_changes(self):
        t=TASKS[0]
        q=dict(b=1,topic='issue label',phrase='rain window')
        history_={t:{'0':dict(question=q,n=42,matched=21,changed=7,
             values={k:dict(gain=.5,net=3.)for k in [TOPIC,TEXT]},
             examples={k:[dict(credit=.125,chosen='yes',peer='no',at=4)]for k in [TOPIC,TEXT]})}}
        for key in (TOPIC,TEXT):
            a=history(t,'0',key,PAID,history_)
            b=history(t,'0',key,HIDDEN,history_)
            c=history(t,'0',key,MOVED,history_)
            for v in (a,b,c):self.assertIn('"yes" alternative "no"',v)
            self.assertNotIn('0.125',b)
            self.assertIn('+0.125',a)
            self.assertIn('-0.125',c)

    def test_retrieved_source_and_words_do_not_mix(self):
        t=TASKS[0]
        def q(k):
            return dict(t=t,slot=0,arm=k,a=0,b=1,aim=0,topic='same'if k in (BOTH,NO_WORD)else 'other',
                        phrase=k+' cue')
        with patch('value_publicationplan.alternatives',return_value=[('1_0','typical cues')]):
            frame=configure(t,[q(k)for k in [FIRST,*FACTOR]])
        p=frame['program']
        j=frame['options'][BOTH][0]
        for name in (TITLE,LOCKED):
            r=frame['match'][name][str(j)]
            self.assertEqual(p[j][0],p[r][0])
            self.assertNotEqual(p[j][1],p[r][1])
        w=frame['match'][CONSTANT][str(j)]
        self.assertEqual(p[j][1],p[w][1])
        self.assertNotEqual(p[j][0],p[w][0])


if __name__=='__main__':unittest.main()

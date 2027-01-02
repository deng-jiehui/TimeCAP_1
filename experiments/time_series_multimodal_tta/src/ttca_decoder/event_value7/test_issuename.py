import unittest
from unittest.mock import patch
import numpy as np
import value_issuename as card


class SourceBinding(unittest.TestCase):
    def test_no_publisher_duplication_for_revised_notice(self):
        q=dict(heading='zone forecast',issuer='city',kind=card.TEXT)
        self.assertEqual(card.heading(q),card.heading(q|dict(heading='zone forecast amendment')))

    def test_vote_maps_answer_letters_back_to_meanings(self):
        m=np.array([[.8,.1,.1],[.1,.1,.8],[.1,.8,.1]])
        r=card.decision(m)
        self.assertAlmostEqual(r['direct'],.8)
        self.assertTrue(r['yes']and r['hard'])

    def test_position_preference_not_support(self):
        m=np.tile([.8,.1,.1],(3,1))
        r=card.decision(m)
        self.assertAlmostEqual(r['direct'],1./3)
        self.assertFalse(r['yes']or r['hard'])

    def test_consensus_and_abstention_differ(self):
        m=np.array([[.8,.1,.1],[.1,.1,.8],[.9,.05,.05]])
        r=card.decision(m)
        self.assertTrue(r['yes'])
        self.assertFalse(r['hard'])

    def test_one_judgment_per_actual_request_and_series(self):
        cards={'a':{'x':'one'},'b':{'x':'one','y':'two'}}
        with patch.object(card,'questions',return_value=['news']):
            w,i=card.jobs(cards)
            self.assertEqual(len(w),6)
            self.assertEqual(i['a']['news']['x'],i['b']['news']['x'])
            self.assertNotEqual(i['b']['news']['x'],i['b']['news']['y'])


if __name__=='__main__':unittest.main()

"""Verify denominators and counterfactual control checks on artificial, label-free records."""
import unittest
from unittest.mock import patch
from collections import defaultdict
import query_effects as q
import numpy as np
from query_effects import reader_difference, preference_signs, TASKS
from query_effects import (compare, inspect, request_text, BASE, MAIN, FRESH, AUTOMATIC, SHUFFLE,
                           TARGET, INIT, ALT, SEEDS)


def example(arm=INIT):
    k = len(SEEDS)
    return dict(key=np.array([['key', '']] * k), article=np.array([['doc', '']] * k),
                hash=np.array([['body', '']] * k), pred=np.zeros((k, 2), dtype=int),
                status=np.array([['search', 'empty']] * k), request=np.full((k, 2), arm),
                p=np.array([[[.6,.4], [.65,.35]]] * k), alpha=.25)


class Effects(unittest.TestCase):
    def test_abstention_and_novel_text(self):
        rows = (INIT, ALT, MAIN, FRESH, AUTOMATIC, TARGET, SHUFFLE)
        groups = {a: example(a) for a in (*rows, BASE)}
        proposed = {a: np.array([['local forecast Monday', 'notice']] * len(SEEDS)) for a in rows}
        for tag in (MAIN, SHUFFLE):
            groups[tag]['request'] = np.full((len(SEEDS), 2), INIT)
        proposed[FRESH] = np.array([['local forecast Tuesday', 'notice']] * len(SEEDS))
        proposed[FRESH][0, 0] = 'local warning'
        raw = {'key': [.05, .1, .85]}
        stats = {r['arm']: r for r in inspect('synthetic', groups, proposed, raw)}
        x = stats[FRESH]
        self.assertEqual((x['different_text'], x['different_normalized']), (len(SEEDS), 1))
        self.assertEqual((x['normalized_outside_pair'], x['passage_outside_pair']), (1, 0))
        self.assertEqual((x['abstain_largest'], x['untouched']), (len(SEEDS), 2*len(SEEDS)))
        self.assertEqual((x['calendar_pattern'], x['contains_digits']), (2, 0))
        self.assertEqual(x['submitted'], 2*len(SEEDS))

    def test_same_news_different_passage(self):
        a, b = example(), example()
        a['p'][0, 0] = [.49,.51]
        a['pred'][0, 0] = 1
        with self.assertRaises(AssertionError):
            compare(a, b)  # Same prompt, strength and prior cannot produce different probabilities.
        a['key'][0, 0], a['hash'][0, 0] = 'new', 'diff'
        counts = compare(a, b)
        self.assertEqual((counts['document'], counts['span'], counts['posterior']), (0, 1, 1))
        self.assertEqual((counts['dates_any'], counts['individual'], counts['votes']), (1, 1, 0))

    def test_direction_and_abstention(self):
        left, right = example(), example()
        left['key'][:,0] = ['new', 'nil', 'new']
        right['key'][:,0] = ['nil', 'old', 'old']
        raw = {'new': [.7,.2,.1], 'old': [.2,.7,.1], 'nil': [.1,.1,.8]}
        x = reader_difference(left, right, raw)
        self.assertEqual(x['becomes_directional'], 1)
        self.assertEqual(x['becomes_insufficient'], 1)
        self.assertEqual(x['different_direction'], 1)
        self.assertEqual(sum(x.values()), 3)

    def test_same_article_two_valid_passages(self):
        rows = defaultdict(list)
        doc = dict(body='firstsecond', ranges=[(0, 5), (5, 11)], ts=7200)
        docs = {'doc': doc}
        views = {k:dict(part=q.S, task=TASKS[0], cut=10800, start=14400, items=['doc']) for k in 'ab'}
        a = example()
        a['hash'] = np.array([[q.signature(x), ''] for x in ('first', 'first', 'second')])
        with patch.object(q, 'ROUTES', [INIT]), patch.object(q, 'file_at', return_value=36000):
            q.check_sources(rows,TASKS[0],list('ab'),{INIT:a},docs,views)
            verified = next(q.source_summary(rows,docs))
            self.assertEqual((verified['documents'], verified['passages'], verified['hours_median']), (1,2,1))
            doc['ts'] = 10800
            with self.assertRaises(AssertionError):
                q.check_sources(rows,TASKS[0],list('ab'),{INIT:a},docs,views)
        doc['body'] = 'thirdsecond'
        with self.assertRaises(AssertionError):
            list(q.source_summary(rows,docs))

    def test_training_signs(self):
        cases = [dict(task=TASKS[0], first=a, second=b, direction=int(np.sign(a-b)))
                 for a,b in [(-1,-2), (2,1), (1,-1), (0,-1), (1,1)]]
        row = preference_signs(cases)[-1]
        self.assertEqual(row['preferences'], 4)
        self.assertEqual(row['fit'], 5)
        self.assertEqual(row['both_negative'], 1)
        self.assertEqual(row['opposite'], 1)
        self.assertEqual(row['exactly_one_zero'], 1)

    def test_request_matches_assigned_origin(self):
        ids = ['origin-1', 'origin-2']
        a = dict(requests={INIT: ('search', 'first'), ALT: ('search', 'second')},
                 choices={MAIN: [ALT] * len(SEEDS)})
        data = {uid: (a, dict(questions=[dict(id=uid, status='search', query='free')] * len(SEEDS)))
                for uid in ids}
        self.assertTrue((request_text(ids, data, FRESH, example(FRESH)) == 'free').all())
        self.assertTrue((request_text(ids, data, MAIN, example(ALT)) == 'second').all())
        with self.assertRaises(AssertionError):
            request_text(ids, data, MAIN, example(INIT))


if __name__ == '__main__':
    unittest.main()

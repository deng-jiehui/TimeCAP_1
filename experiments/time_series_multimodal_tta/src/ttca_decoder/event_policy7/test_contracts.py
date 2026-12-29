"""Synthetic interface tests. They assert no empirical gain."""
from dataclasses import replace
from hashlib import sha256
from unittest import TestCase, main
from contracts import Branch, Confirmation, Evidence, Rule, admissible, approve, compare


class TrainingContracts(TestCase):
    raw = b"archived source response"
    notice = Evidence("original-v1", "event", sha256(raw).hexdigest(), 31, 32, "area", "x",
                      "notice", 50, 71)

    def read(self, item, seen=frozenset()):
        return admissible(item, self.raw, cutoff=40, horizon_end=60, scope="area",
                          variable="x", event_only=True, seen=seen)

    def test_time_and_revision(self):
        self.assertEqual(self.read(self.notice), "ok")
        for change in [dict(version_available=40), dict(published=0),
                       dict(withdrawn_at=39), dict(digest="wrong"), dict(scope="elsewhere"),
                       dict(start=60), dict(variable="unrelated"), dict(kind="observed")]:
            self.assertNotEqual(self.read(replace(self.notice, **change)), "ok")

    def test_no_credit_for_duplicate_or_routine(self):
        self.assertNotEqual(self.read(self.notice, frozenset({"original-v1"})), "ok")
        self.assertNotEqual(self.read(replace(self.notice, product="routine")), "ok")

    def test_feedback_is_delayed_and_paired(self):
        a = Branch("t", 40, 70, "shared", "ask", (.25, .75), 40, 1)
        b = replace(a, action="stop", probabilities=(.5, .5), queries=0)
        def reward(x, y=1, release=76, update=77):
            return compare(x, b, y=y, released_at=release, update_at=update, next_cutoff=80)
        self.assertEqual(reward(a), (.1875, "ask"))
        self.assertEqual(reward(a, y=0)[1], "stop")
        self.assertEqual(reward(replace(a, probabilities=b.probabilities)), (0., None))
        for change in [dict(prefix="different"), dict(case="another"),
                       dict(frozen_at=78), dict(queries=3), dict(probabilities=(.2, .7))]:
            with self.assertRaises(ValueError):
                reward(replace(a, **change))
        for release, update in [(57, 70), (78, 75), (78, 81)]:
            with self.assertRaises(ValueError):
                reward(a, release=release, update=update)

    rule = Rule("proposal-v1", ("matches",), ("retracted",), 1, 1, 10, 90)

    def test_confirmation_is_out_of_time(self):
        ok = Confirmation("proposal-v1", 11, 29, 35, .01, False, True, True)
        self.assertTrue(approve(self.rule, ok, as_of=37))
        for change in [dict(rule_key="revised"), dict(block_start=9), dict(last_release=38),
                       dict(lower_gain=0.), dict(contradicted=True), dict(informative=False),
                       dict(enough_support=False)]:
            self.assertFalse(approve(self.rule, replace(ok, **change), as_of=37))

    def test_rule_needs_complete_facts(self):
        def trigger(facts, certified=37, t=50):
            return self.rule.trigger(facts, cutoff=t, certified_at=certified, classes=2)
        good = dict(matches=True, retracted=False)
        self.assertEqual(trigger(good), 1)
        self.assertEqual(trigger(good, certified=None), 0)
        self.assertEqual(trigger(good, t=37), 0)
        self.assertEqual(trigger(good, t=90), 0)
        for missing in [{}, dict(matches=True), dict(matches=True, retracted=True)]:
            self.assertEqual(trigger(missing), 0)


if __name__ == "__main__":
    main()

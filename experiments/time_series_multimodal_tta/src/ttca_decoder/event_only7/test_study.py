"""No GPU or benchmark outcomes. Exercise the search, failure and scoring contracts."""

from pathlib import Path
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import events
import pipeline
import scores
import study
from inference import Model, hardware
from inputs import History, Row, bounds, digest, publish, read, series
from events import ARMS, Passage, admissible, align, find, predict, request

H = History("Will it rise?", ("no", "yes"), "15 17 18 19", "past trend")
A = Passage("1", "NEWS", "news", 9000, 1000, 1, "one unusual detail about a closure", 0.81)
B = Passage("2", "NEWS", "news", 8000, 2000, 2, "delay in production", 0.61)
C = Passage("3", "NEWS", "news", 7500, 2500, 3, "unexpected corroboration", 0.58)


class ToyArchive:
    names = {"NEWS": "Dated notices"}

    def open(self, q, key, cut):
        assert q == H.question and cut == 10000
        return [A, B, C] if key == "hit" else []


class Fake:
    def __init__(self, path, first="FIND ANY 48 unusual detail"):
        self.first = first
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE replies(key TEXT PRIMARY KEY,result TEXT)")
        self.inputs = []

    def run(self, title, requests):
        self.inputs.extend(requests)
        answers = []
        for msg, n in requests:
            if n:
                v = [0.2, 0.8] if "corroboration" in msg else [0.75, 0.25]
            elif title.endswith("/first"):
                v = self.first
            elif "[body withheld]" in msg:
                v = "FIND NEWS 24 production delay"
            else:
                v = "FIND NEWS 72 unexpected corroboration"
            key = Model.key(msg, n)
            answers.append((key, v))
            self.db.execute("INSERT OR IGNORE INTO replies VALUES (?,?)", (key, json.dumps(v)))
        self.db.commit()
        return answers


class Contracts(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(bounds(100, 120, "cal"), (60, 80))
        self.assertEqual(bounds(100, 120, "history"), (100, 120))
        for stage in ["test", "select", "paper"]:
            with self.assertRaises(ValueError):
                bounds(100, 120, stage)
        for shape in ((24, 5), (20, 4), (20, 6), (20, 9)):
            rows = series(np.ones(shape)).splitlines()[1:]
            self.assertEqual([len(s.split(" = ")[1].split()) for s in rows], [shape[0]] * shape[1])

    def test_hardware_guard(self):
        for card in (2, 3):
            with self.assertRaises(ValueError):
                hardware(card)
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaises(RuntimeError):
                hardware(0)

    def test_input_boundary(self):
        self.assertNotIn(H.summary, predict(H, summary=False))
        self.assertIn(H.summary, predict(H))
        self.assertEqual(set(History.__dataclass_fields__), {"sequence", "summary", "question", "labels"})
        self.assertNotIn("probabilities", request(H, "NEWS").lower())
        for msg in [predict(H), request(H, "NEWS")]:
            self.assertNotIn("READ ", msg)
            self.assertNotIn("after the actual read", msg)

    def test_asof(self):
        view = {"cut": 3000000, "areas": ["here"]}
        doc = {"ts": 2999999, "stream": "news"}
        self.assertTrue(admissible(doc, view, 0))
        self.assertFalse(admissible(doc, view, 1))
        for key, val in (("ts", 3000001), ("ts", 3000000), ("ts", 100), ("origin", 3000001)):
            self.assertFalse(admissible(dict(doc, **{key: val}), view, 0))
        for name in ("discussion", "NOW", "HWO", "board-speeches", "unknown"):
            self.assertFalse(admissible(dict(doc, stream=name), view, 0))

    def test_malformed_calls(self):
        for cmd, kind in [
            (None, "skipped"),
            ("READ 1", "format"),
            ("STOP", "stop"),
            ("FIND NEWS 337 item", "scope"),
            ("FIND NEW 2 foo", "scope"),
        ]:
            self.assertEqual(find([A], cmd), (None, kind))
        self.assertEqual(find([A], "FIND ANY 24 closure", A), (None, "miss"))
        self.assertEqual(find([], None), (None, "empty"))
        self.assertEqual(find([A], "FIND NEWS 24 closure"), (A, "hit"))

    def test_mask_and_alignment(self):
        visible = request(H, "NEWS", "FIND ANY 24 site", A)
        hidden = request(H, "NEWS", "FIND ANY 24 site", A, True)
        self.assertEqual(visible.replace(A.text, "[body withheld]"), hidden)
        self.assertIn(A.header(), hidden)
        self.assertIn(A.text, predict(H, events.render((A, B))))
        left, right = align((A, B), (C, None))
        self.assertEqual(len(left), len(right))
        self.assertEqual(len(left[0].split()), len(right[0].split()))

    def test_replay_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = Fake(root / "cache.sqlite")
            rows = [Row("u1", "2020-01-01", "hit", 10000, H), Row("u2", "2020-01-02", "miss", 10000, H)]
            seal = pipeline.issue(
                root / "history", "history", {"task": rows}, fake, ToyArchive(), "plan", "base"
            )
            data = read(root / "history/forecasts.json")
            self.assertEqual(pipeline.counts(data)["empty"], 1)
            self.assertEqual(pipeline.counts(data)["different_second_document"], 1)
            self.assertEqual(pipeline.counts(data)["class_changes_vs_blind"], 1)
            keys = data["task"]["prompts"]
            self.assertEqual(len({keys[k][1] for k in ARMS if k != "series"}), 1)
            self.assertTrue(all(A.text in s for s, n in fake.inputs if n and B.text in s))
            with patch.object(fake, "run", side_effect=AssertionError):
                self.assertEqual(
                    pipeline.issue(
                        root / "history", "history", {"task": rows}, fake, ToyArchive(), "plan", "base"
                    ),
                    seal,
                )
            with self.assertRaises(RuntimeError):
                publish(root / "history/seal.json", dict())
            (root / "history/forecasts.json").write_text("{}")
            with self.assertRaises(AssertionError):
                pipeline.validate(root / "history", "history", "plan", "base")
            fake.db.close()

    def test_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Fake(Path(tmp) / "cache.sqlite", "STOP")
            data = pipeline.task(fake, "tag", [Row("u", "2020", "hit", 10000, H)], ToyArchive())
            self.assertEqual(data["trace"][0]["agent"]["status"], "skipped")
            self.assertEqual(data["prompts"]["base"], data["prompts"]["agent"])
            fake.db.close()

    def test_paired(self):
        dates = {"x": ["1", "2", "3", "4", "5"], "y": ["1", "2", "3", "4", "5"]}
        w = scores.time_blocks(dates, {"x": 1, "y": 1}, 2, 100)
        np.testing.assert_array_equal(w["x"], w["y"])
        self.assertTrue((w["x"].sum(1) == 5).all())
        self.assertEqual(scores.correct_test(np.ones(3, bool), np.zeros(3, bool))["mcnemar_p"], 0.25)
        y = np.array([0, 1, 0, 1])
        np.testing.assert_allclose(scores.matrices(y, y[None, :], 2, np.ones((1, 4))), 1.0)
        self.assertIsNone(scores.auc(np.zeros(4), np.ones((4, 2)) * 0.5))

    def test_scoring_on_synthetic_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "history"
            meta = [dict(file=f"mock{i}", calendar=i % 3) for i in range(7)]
            (root / "encoder").mkdir()
            publish(root / "tasks.json", meta)
            groups, data = {}, {}
            for j, spec in enumerate(meta):
                t = spec["file"]
                y = (np.arange(18) + j) % 2
                ids = [t + str(i) for i in range(18)]
                np.savez(root / "encoder" / (t + ".npz"), ids=["fit"] + ids, tr=np.arange(1), valid_y=y)
                groups[t] = [Row(uid, str(i + 10), "miss", 10000, H) for i, uid in enumerate(ids)]
                data[t] = dict(
                    ids=ids,
                    dates=[r.date for r in groups[t]],
                    probs={k: np.eye(2)[y if k == "agent" else 1 - y].tolist() for k in ARMS},
                )
            seal = {"forecast": publish(folder / "forecasts.json", data)}
            publish(
                folder / "counts.json",
                dict.fromkeys(
                    [
                        "assigned",
                        "empty",
                        "agent_any_invalid",
                        "agent_no_documents",
                        "agent_invalid_and_no_documents",
                        "automatic_no_documents",
                        "blind_no_documents",
                        "different_queries",
                        "different_second_document",
                        "class_changes_vs_blind",
                    ],
                    0,
                ),
            )
            orig = scores.evaluate
            with (
                patch.object(scores, "QUESTIONS", root / "tasks.json"),
                patch.object(scores, "WINDOWS", root),
                patch.object(scores, "evaluate", side_effect=lambda *x: orig(*x, reps=60)),
            ):
                scores.grade(folder, "history", groups, seal)
                with patch.object(scores, "checked_labels", side_effect=AssertionError):
                    scores.grade(folder, "history", groups, seal)
            self.assertEqual(read(folder / "scored.json")["seal"], digest(seal))
            study.report(folder)
            self.assertIn("+100.000", (folder / "结果.md").read_text())


if __name__ == "__main__":
    unittest.main()

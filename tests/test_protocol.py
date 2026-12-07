import tempfile
import unittest
from collections import Counter
from pathlib import Path

from track1.data import FIELDS, f1_metrics, prepare, source_clusters, test_rows, write
from track1.network import order_targets, reference_index, shuffled_targets
from track1.smoke import examples


class Protocol(unittest.TestCase):
    def test_macro(self):
        m = f1_metrics([0, 0, 1, 2], [0, 2, 1, 2])
        self.assertAlmostEqual(m["macro_f1"], 7 / 9)
        self.assertEqual(m["confusion"][0][2], 1)

    def test_near_and_exact(self):
        _, rows = examples()
        duplicate = dict(rows[0], group_id="train-000001")
        near = dict(rows[1], group_id="near")
        near.update({k: v + " end" for k, v in rows[1].items() if k in FIELDS})
        source = rows + [duplicate, near]
        roots, exact, pairs = source_clusters(source)
        self.assertEqual(roots[0], roots[-2])
        self.assertEqual(roots[1], roots[-1])
        self.assertGreater(exact, 0)
        self.assertTrue(pairs)
        with tempfile.TemporaryDirectory() as tmp:
            raw, split = Path(tmp) / "raw", Path(tmp) / "split"
            write(raw, source)
            groups = prepare(raw, split)["groups"]
            self.assertEqual(groups[duplicate["group_id"]], groups[rows[0]["group_id"]])
            self.assertNotEqual(groups[duplicate["group_id"]][0], "blind")

    def test_order(self):
        import random
        rng = random.Random(19)
        spans = ["".join(rng.choices("abcdefghi", k=100)) for _ in range(4)]
        h = " ".join(spans)
        idx = reference_index(h)
        self.assertEqual(order_targets(h, idx, spans)[0], [1]*6)
        self.assertEqual(order_targets(h, idx, spans[::-1])[0], [0]*6)
        self.assertEqual(order_targets(h, idx, [""]*4)[0], [-1]*6)
        items = [dict(label=i//4, lang="en", coverage=.45, order=[i % 2, -1]) for i in range(8)]
        d = shuffled_targets(items, 41)
        for a in (0, 4):
            self.assertEqual(Counter(x["order"][0] for x in items[a:a+4]), Counter(x["order"][0] for x in d[a:a+4]))
        self.assertTrue(all(x["order"][1] == -1 for x in d))

    def test_testfile(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input"
            write(p, [{"id": 0, "text": ""}, {"id": "0", "text": "测试"}])
            self.assertEqual([r["id"] for r in test_rows(p)], [0, "0"])
            write(p, [{"id": 0, "text": ""}] * 2)
            with self.assertRaises(ValueError):
                test_rows(p)

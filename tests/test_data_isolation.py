import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from track1.data import FIELDS, dataset, digest, verified_split, write


class DataIsolation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "train.json"
        self.split_path = Path(tmp.name) / "split.json"
        self.groups = {phase: [phase, "en", f"cluster-{phase}"] for phase in ("train", "dev", "blind")}
        self.rows = [dict(zip(FIELDS, [f'{phase} text with escaped \\" and {{"group_id":"decoy"}}'] * 3),
                          nested={"group_id": "nested"}, group_id=phase) for phase in self.groups]

    def write_split(self):
        write(self.split_path, dict(source_sha256=digest(self.source), groups=self.groups))

    def test_only_requested_partition_payload_is_decoded(self):
        loads = json.loads
        for indent in (None, 2):
            # 禁止折正文含无效 UTF-8，整文件解码或解码单条禁止记录都会失败。
            encoded = json.dumps(self.rows, indent=indent).encode().replace(b"blind text", b"\xff blind text")
            self.source.write_bytes(encoded)
            self.write_split()
            for phase in ("train", "dev", None):
                decoded = []

                def guarded_loads(payload, *args, **kwargs):
                    value = loads(payload, *args, **kwargs)
                    if isinstance(value, dict) and "group_id" in value:
                        decoded.append(value["group_id"])
                        self.assertEqual(value["group_id"], phase)
                    return value

                with (
                    self.subTest(indent=indent, phase=phase),
                    patch("track1.data.json.loads", side_effect=guarded_loads),
                    patch("track1.data.normalize", side_effect=AssertionError("读取分区不应规范化正文")),
                ):
                    if phase is None:
                        verified_split(self.split_path, self.source)
                        self.assertEqual(decoded, [])
                    else:
                        actual = dataset(self.source, self.split_path, phase)
                        self.assertEqual(decoded, [phase])
                        self.assertEqual([r["id"] for r in actual], [f"{phase}/{i}" for i in range(3)])
                        expected = next(row for row in self.rows if row["group_id"] == phase)
                        self.assertEqual([r["text"] for r in actual], [expected[field] for field in FIELDS])

    def test_wrong_fingerprint_and_missing_or_repeated_ids_are_rejected(self):
        write(self.source, self.rows)
        self.write_split()
        write(self.source, self.rows[:2])
        with self.assertRaisesRegex(ValueError, "指纹"):
            dataset(self.source, self.split_path, "train")
        for rows in (self.rows[:2], self.rows[:2] + self.rows[:1]):
            write(self.source, rows)
            self.write_split()
            with self.assertRaisesRegex(ValueError, "切分清单"):
                dataset(self.source, self.split_path, "train")

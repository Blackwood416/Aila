"""Run with python -m unittest discover -s tests/utils -p test_align_safetensors.py."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "align_safetensors.py"
INDEX = "model.safetensors.index.json"


def u8(start, end):
    return {"dtype": "U8", "shape": [end - start], "data_offsets": [start, end]}


def write_shard(path, header, payload):
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "src"
        self.src.mkdir()
        self.dst = self.src.with_name("aligned")

    def convert(self, ok=True, destination=None):
        proc = subprocess.run([sys.executable, TOOL, self.src, destination or self.dst],
                              capture_output=True, text=True)
        if ok:
            self.assertEqual(proc.returncode, 0, proc.stderr)
        else:
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Traceback", proc.stderr)

    def test_single_shard_preserves_data_and_empty_tensor(self):
        file = self.src / "model.safetensors"
        metadata = {"format": "pt", "note": "自测"}
        header = {"__metadata__": metadata, "b": u8(3, 5), "a": u8(0, 3), "empty": u8(3, 3)}
        write_shard(file, header, b"abc\xff\x00")
        original = file.read_bytes()
        self.convert()
        self.assertEqual(original, file.read_bytes())
        raw = (self.dst / file.name).read_bytes()
        base = 8 + struct.unpack_from("<Q", raw)[0]
        out = json.loads(raw[8:base])
        self.assertEqual(out.pop("__metadata__"), metadata)
        for name, payload in [("a", b"abc"), ("empty", b""), ("b", b"\xff\x00")]:
            a, b = out[name]["data_offsets"]
            self.assertEqual((base + a) % 4096, 0)
            self.assertEqual(raw[base + a:base + b], payload)
            self.assertEqual(out[name]["shape"], [len(payload)])
        self.assertEqual(raw[base + 3:base + 4096], bytes(4093))

    def test_shards_and_tokenizer(self):
        weights = {}
        for n in ("one", "two"):
            name = n + ".safetensors"
            write_shard(self.src / name, {n: u8(0, 2), n + ".q": u8(2, 3)}, b"abc")
            weights[n] = weights[n + ".q"] = name
        (self.src / INDEX).write_text(json.dumps({"weight_map": weights}))
        (self.src / "tokenizer-compat").mkdir()
        (self.src / "tokenizer-compat/tokenizer.json").write_text("{}")
        (self.src / "config.json").write_text("{}")
        (self.src / "unrelated.txt").write_text("local")
        self.convert()
        self.assertEqual((self.dst / INDEX).read_bytes(), (self.src / INDEX).read_bytes())
        self.assertTrue((self.dst / "tokenizer-compat/tokenizer.json").is_file())
        self.assertTrue((self.dst / "config.json").is_file())
        self.assertFalse((self.dst / "unrelated.txt").exists())

    def test_rejects_bad_offsets_and_reserved_names(self):
        for header in ({"a": u8(0, 4)}, {"a": u8(1, 3)}, {"a": u8(0, 2), "b": u8(1, 3)},
                       {"__win10_pad_1": u8(0, 3)}):
            with self.subTest(header=header):
                write_shard(self.src / "model.safetensors", header, b"abc")
                self.convert(ok=False)
                self.assertFalse(self.dst.exists())

    def test_invalid_index_or_partial_copy_is_never_published(self):
        write_shard(self.src / "a.safetensors", {"a": u8(0, 1)}, b"a")
        for weights in ({"a": "../a.safetensors"}, {"wrong": "a.safetensors"},
                        {"a": "a.safetensors", "b": "missing.safetensors"}):
            with self.subTest(weights=weights):
                (self.src / INDEX).write_text(json.dumps({"weight_map": weights}))
                self.convert(ok=False)
                self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def test_no_overwrite_or_nested_copy(self):
        write_shard(self.src / "model.safetensors", {"a": u8(0, 1)}, b"a")
        self.dst.mkdir()
        sentinel = self.dst / "keep"
        sentinel.write_bytes(b"keep")
        for path in (self.dst, self.src, self.src / "nested"):
            self.convert(ok=False, destination=path)
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertFalse((self.src / "nested").exists())

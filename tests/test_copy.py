"""Offline checks for scoring, splits, archived predictions and SFT supervision."""
import unittest
from copylab.data import audit, split, selection
from copylab.replay import align, exact, hits, panel, probe_counts
from copylab.sft import encode, pad_items


class StubTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        return [20, 30]

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class CopyTests(unittest.TestCase):
    def test_whitespace_and_unicode_are_significant(self):
        for a,b in [("a", "a "), ("a\n", "a"), ("é", "e\u0301"), ("xy", "x\u200by")]:
            self.assertFalse(exact(a,b))
        self.assertTrue(exact("x\n ", "x\n "))

    def test_bad_coverage(self):
        task = [{"id":"x"}, {"id":"y"}]
        for outputs in [task[:1], task[:1] * 2, [{"id":"x"}, {"id":"z"}]]:
            with self.assertRaises(ValueError):
                align(task, outputs)

    def test_splits(self):
        self.assertEqual(audit(), (4096, 12288))
        selected = selection()
        self.assertEqual(len(selected), 256)
        self.assertTrue({r["id"] for r in selected} <= {r["id"] for r in split("validation")})

    def test_supervision(self):
        tok = StubTokenizer()
        a,b = [encode(tok, {"prompt":"test", "target":x}) for x in ["x", "x "]]
        batch = pad_items([a,b], 0)
        self.assertEqual(batch["labels"], [[-100,-100,120,99,-100], [-100,-100,120,32,99]])
        self.assertEqual(batch["attention_mask"][0], [1,1,1,1,0])
        with self.assertRaises(ValueError):
            encode(tok, {"prompt":"test", "target":"a"*766, "id":"long"})

    def test_results(self):
        blind, old = panel("blind"), panel("legacy_test")
        self.assertEqual([len(hits(blind,k)) for k in "ABCDFG"], [405,1021,233,796,826,1021])
        self.assertEqual([len(hits(old,k)) for k in "ABCDFG"], [125,155,256,146,256,256])
        self.assertEqual(hits(blind,"A") - hits(blind,"B"), set())
        self.assertEqual(hits(blind,"G") - hits(blind,"B"), {"blind-0602"})
        self.assertEqual(hits(blind,"B") - hits(blind,"G"), {"blind-0436"})

    def test_training_probes(self):
        self.assertEqual(probe_counts(), (256, 0, 1024))


if __name__ == "__main__":
    unittest.main()

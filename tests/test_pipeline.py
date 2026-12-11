"""Smoke tests: run with `python -m unittest discover tests`."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from callsynth.config import load_config, load_jsonl
from callsynth.dataset import build_dataset
from callsynth.evaluate import evaluate, structural_issues
from callsynth.generator import generate_dataset


class PipelineTest(unittest.TestCase):
    def test_end_to_end_mock(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "t.jsonl"
            convs, log = generate_dataset(cfg, 10, "mock", raw, seed=1)
            self.assertEqual(len(convs), 10 * len(cfg["intents"]))
            self.assertEqual(len(load_jsonl(raw)), len(convs))
            self.assertTrue(all(not structural_issues(c) for c in convs))
            r = evaluate(convs, cfg)
            self.assertEqual(r["coverage"]["missing_intents"], [])
            df, stats = build_dataset(convs, Path(d) / "final")
            self.assertEqual(set(df.split), {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()

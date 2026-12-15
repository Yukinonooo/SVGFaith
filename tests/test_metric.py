"""Compare the public batch path with the reference using deterministic model fixtures."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from svgfaith import SVGFaith
from svgfaith import infer


class MetricTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root / "a.png", self.root / "b.png"
        Image.new("RGB", (12, 16), "white").save(self.a)
        Image.new("RGB", (16, 12), "black").save(self.b)
        self.graph = json.dumps({"tuples": [
            {"id": 1, "question": "Is there a bird?", "parents": []},
            {"id": 2, "question": "Is it blue?", "parents": [1]},
        ]})
        self.load = self.mock("_load_pair", return_value=(None, None))
        self.generate = self.mock("_generate_text", return_value=self.graph)
        self.verify = self.mock("_yes_no_probability", side_effect=lambda m, p, img, q, pol:
                                0.8 if "blue" in q else img.getpixel((0, 0))[0] / 255)

    def mock(self, attr, **kwargs):
        patcher = patch.object(infer, attr, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_reference_parity_and_order(self):
        expected = [infer.score_prompt_and_image("bird", p, None, None, None, None)
                    for p in (self.b, self.a)]
        self.generate.reset_mock()
        metric = SVGFaith()
        details = metric.score(["bird", "bird"], [self.b, self.a], return_details=True)
        self.assertEqual(details, expected)
        self.assertEqual(metric.score("bird", self.a), 0.9)
        self.assertEqual(metric.score(["bird", "bird"], [self.b, self.a]), [0.2, 0.9])
        self.assertEqual(self.generate.call_count, 1)
        self.assertEqual(self.load.call_count, 2)
        details[0]["questions"][1]["parents"].clear()
        self.assertEqual(metric.score("bird", self.b), 0.2)
        self.assertEqual(self.generate.call_args.args[-1], 40000)

    def test_residency_and_eviction(self):
        metric = SVGFaith(keep_resident=True, cache_size=1)
        metric.score(["a", "b", "a"], [self.a] * 3)
        self.assertEqual(self.generate.call_count, 2)
        metric.score("a", self.a)
        self.assertEqual(self.generate.call_count, 3)
        metric.clear_cache()
        metric.score("a", self.a)
        self.assertEqual(self.generate.call_count, 4)
        self.assertEqual(self.load.call_count, 2)
        metric.close()
        metric.score("a", self.a)
        self.assertEqual(self.load.call_count, 4)

    def test_no_cross_call_cache(self):
        metric = SVGFaith(cache_size=0)
        metric.score(["a", "a"], [self.a, self.a])
        metric.score("a", self.a)
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual([c.kwargs["processor"] for c in self.load.call_args_list],
                         [False, True, False, True])

    def test_no_truncation_or_fake_scores(self):
        metric = SVGFaith()
        self.assertEqual(metric.score([], []), [])
        with self.assertRaises(ValueError):
            metric.score(["a"], [self.a, self.b])
        with self.assertRaises(TypeError):
            metric.score("a", [self.a])
        with self.assertRaises(FileNotFoundError):
            metric.score("a", self.root / "missing.png")
        self.load.assert_not_called()
        self.generate.return_value = "{}"
        with self.assertRaises(ValueError):
            metric.score("a", self.a)
        self.verify.assert_not_called()

    def test_cli(self):
        inp, out = self.root / "pairs.jsonl", self.root / "result.jsonl"
        data = [{"id": i, "prompt": "鸟", "image": path.name}
                for i, path in enumerate((self.b, self.a))]
        inp.write_text("".join(json.dumps(row) + "\n" for row in data))
        with patch("sys.argv", ["svgfaith", "--input", str(inp), "--output", str(out)]):
            infer.main()
        self.generate.assert_called_once()
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([r["id"] for r in rows], [0, 1])
        self.assertEqual([r["score"] for r in rows], [0.2, 0.9])
        single = io.StringIO()
        with patch("sys.argv", ["svgfaith", "--prompt", "鸟", "--image", str(self.b)]):
            with redirect_stdout(single):
                infer.main()
        self.assertEqual(json.loads(single.getvalue()),
                         {key: rows[0][key] for key in ("score", "questions")})

    def test_reject_malformed_jsonl(self):
        path = self.root / "broken.jsonl"
        for invalid in ('', '{}', '{', '{"prompt":"x","image":"x","score":0}'):
            path.write_text(invalid)
            with self.assertRaises(ValueError):
                infer._read_batch(path)
        self.load.assert_not_called()

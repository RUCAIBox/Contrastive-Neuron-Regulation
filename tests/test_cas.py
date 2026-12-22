"""Offline regression tests for the signed Eq. (4) coefficients."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy import stats


SCRIPT = Path(__file__).resolve().parents[1] / "cnr" / "analyze_neurons.py"
KEYS = ("mean_delta", "paired_d", "consistency", "pvalue", "length_corr")


class CasTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gap = np.arange(1, 33)
        noise = np.random.default_rng(42).normal(size=(32, 5))
        self.delta = (noise + np.array([1.0, 1.3, 1.6, 1.9, 2.2])
                      + self.gap[:, None] * np.array([.01, -.01, .03, -.02, .02]))
        activations = self.delta[:, None, :]
        for stat in ("mean", "max", "std"):
            np.save(self.root / f"long_{stat}.npy", activations + 5.)
            np.save(self.root / f"short_{stat}.npy", np.full_like(activations, 5.))
        (self.root / "meta.json").write_text(json.dumps(
            dict(model_path="synthetic", n_layers=1, intermediate_dim=5)))
        (self.root / "pairs.jsonl").write_text("".join(
            json.dumps(dict(long_cot_tokens=10 + int(g), short_cot_tokens=10)) + "\n"
            for g in self.gap))

    def analyze(self, *args):
        subprocess.run([sys.executable, str(SCRIPT), "--act_dir", str(self.root),
                        "--paired_data", str(self.root / "pairs.jsonl"),
                        "--out_dir", str(self.root), *args], check=True)
        return json.loads((self.root / "neuron_rankings_positive.json").read_text())

    def test_equation_4(self):
        result = self.analyze()
        config = result["config"]
        self.assertEqual(config["score_weights"], dict(zip(KEYS, [.30, -.25, -.25, -.10, -.10])))
        self.assertEqual(config["fuse_weights"], dict(mean=.5, max=.3, std=.2))
        d = self.delta
        z = stats.zscore
        mean = d.mean(axis=0)
        effect = mean / (d.std(axis=0, ddof=1) + 1e-8)
        consistency = (d > 0).mean(axis=0)
        reliability = -np.log10(stats.ttest_1samp(d, 0).pvalue)
        corr = np.array([np.corrcoef(col, self.gap)[0, 1] for col in d.T])
        expected = (.30 * z(mean) - .25 * z(effect) - .25 * z(consistency)
                    - .10 * z(reliability) - .10 * z(np.maximum(corr, 0)))
        rows = result["layer_results"][0]["top_rows"]
        self.assertEqual([r["neuron_idx"] for r in rows], np.argsort(-expected).tolist())
        np.testing.assert_allclose([r["score"] for r in rows], sorted(expected, reverse=True), atol=1e-7)

    def test_legacy_overrides(self):
        result = self.analyze(*(f"--w_{k}=1" for k in KEYS))
        self.assertEqual(result["config"]["score_weights"], dict.fromkeys(KEYS, 1.0))


if __name__ == "__main__":
    unittest.main()

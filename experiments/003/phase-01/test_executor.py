import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import execute
from corpus import Partition
from corpus_manifest import load_manifest
from generate import Vocabulary, load_checkpoint
from run_training import update_weights


class ExecutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chars = load_checkpoint(execute.BASELINE)["vocabulary"]

    def setUp(self):
        self.settings = {**execute.EXPERIMENT, "final_step": 3, "eval4_interval": 1, "eval64_interval": 1,
                         "snapshot_interval": 1, "batch_size": 1}
        self.parts = (Partition(["A manhã"*21, "O homem"*21], Vocabulary(self.chars), 128),) * 2

    def init(self):
        return execute.initialize(self.chars, self.settings)

    def assert_state(self, a, b):
        if isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_state(a[key], b[key])
        elif torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
        else:
            self.assertEqual(a, b)

    def test_initialization_and_fixed_vocabulary(self):
        model, optimizer, rng = self.init()
        historical = load_checkpoint(execute.BASELINE)
        self.assert_state(model.state_dict(), historical["model"])
        self.assert_state(torch.get_rng_state(), historical["torch_rng"])
        self.assert_state(rng.get_state(), historical["train_rng"])
        self.assertFalse(optimizer.state)
        self.assertEqual(model.token.num_embeddings, 101)
        self.assertEqual(model.head.out_features, 101)

    def test_original_updates_and_rng_preserving_evaluation(self):
        model, optimizer, rng = self.init()
        for _ in range(2):
            update_weights(model, optimizer, self.parts[0], 1, rng)
        expected = model.state_dict(), optimizer.state_dict(), torch.get_rng_state(), rng.get_state()
        model, optimizer, rng = self.init()
        execute.update(model, optimizer, self.parts[0], 1, rng)
        execute.evaluate_fixed(model, self.parts[1], 1, 43, 4)
        self.assertTrue(model.training)
        execute.update(model, optimizer, self.parts[0], 1, rng)
        actual = model.state_dict(), optimizer.state_dict(), torch.get_rng_state(), rng.get_state()
        for a, b in zip(expected, actual):
            self.assert_state(a, b)

    def test_continuous_and_resume(self):
        config = {**self.settings, "vocabulary": self.chars, "architecture": {"context": 128},
                  "fingerprint": execute.EXPECTED}
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("reference", "interrupted")]
            for path in paths:
                path.mkdir()
            with patch("execute.evaluate_fixed", return_value=(2., 2.)):
                execute.run(*self.init(), self.parts, config, paths[0], paths[0])
                original = execute.update
                calls = 0

                def stop_after_two(*args):
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        raise OSError("simulação")
                    return original(*args)

                with patch("execute.update", side_effect=stop_after_two), self.assertRaises(OSError):
                    execute.run(*self.init(), self.parts, config, paths[1], paths[1])
                saved = load_checkpoint(paths[1]/"latest.pt")
                self.assertEqual(saved["step"], 2)
                self.assertFalse((paths[1]/"final.pt").exists())
                with self.assertRaisesRegex(ValueError, "incompatível"):
                    execute.restore(saved, *self.init(), {**config, "seed": 123})
                execute.run(*self.init(), self.parts, config, paths[1], paths[1], resume=True)
            a, b = (load_checkpoint(p/"final.pt") for p in paths)
            for key in ("model", "optimizer", "torch_rng", "train_rng", "best", "evaluation", "step"):
                self.assert_state(a[key], b[key])
            self.assertEqual(load_checkpoint(paths[1]/"best.pt")["step"], 0)

    def test_minimum_and_nonfinite_guards(self):
        best = execute.best_result(None, 0, 2.)
        self.assertEqual(execute.best_result(best, 500, 2.)["step"], 0)
        self.assertEqual(execute.best_result(best, 500, 1.)["step"], 500)
        with self.assertRaises(FloatingPointError):
            execute.finite_tensors([torch.tensor(float("inf"))], "Gradientes")
        model, optimizer, rng = self.init()
        with patch("execute.loss_on", return_value=torch.tensor(float("nan"))), self.assertRaises(FloatingPointError):
            execute.update(model, optimizer, self.parts[0], 1, rng)
        self.assertFalse(optimizer.state)

    def test_holdout_and_document_windows(self):
        with self.assertRaisesRegex(ValueError, "Selecione"):
            load_manifest(execute.PREPARATION/"holdout.json")
        windows = self.parts[0].starts.tolist()
        self.assertEqual(windows, list(range(19)) + list(range(147,166)))

    def test_existing_destination_is_rejected_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sentinel = path/"latest.pt"
            sentinel.write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError, "Diretório"):
                execute.preflight(execute.MANIFEST, execute.EXPECTED, [], self.settings, path, path, False)
            self.assertEqual(sentinel.read_bytes(), b"preserve")

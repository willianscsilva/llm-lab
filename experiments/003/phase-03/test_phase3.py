import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

import execute as phase
from corpus import Partition
from generate import Vocabulary, load_checkpoint
from model import Config


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chars = load_checkpoint(phase.protocol.BASELINE)["vocabulary"]

    def setUp(self):
        self.config = {**phase.EXPERIMENT, "final_step": 3, "snapshot_interval": 3,
                       "eval4_interval": 1, "eval64_interval": 1, "batch_size": 1,
                       "architecture": asdict(Config(101)), "vocabulary": self.chars,
                       "fingerprint": phase.EXPECTED, "implementation_sha256": phase.implementation_hashes()}
        self.parts = (Partition(["A manhã"*21, "O homem"*21], Vocabulary(self.chars), 128),)*2

    def initialize(self):
        return phase.initialize(self.chars, self.config)

    def comparable(self, first, second):
        if torch.is_tensor(first):
            self.assertTrue(torch.equal(first, second))
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.comparable(first[key], second[key])
        else:
            self.assertEqual(first, second)

    def fixture(self, out):
        model, optimizer, rng = self.initialize()
        best = None
        rows = []
        for step, loss in enumerate((2., 1., 1.5)):
            best = phase.best_result(best, step, loss)
            rows.append({**phase.row(step, (1., loss)), "best_step": best["step"],
                         "best_validation_loss": best["loss"]})
            state = phase.capture(model, optimizer, rng, self.config, dict(
                step=step, metrics=rows, evaluation=rows, best=best, update_seconds=0., elapsed_seconds=0.))
            phase.persist(out, state, self.config)
        return phase.state_path(out, 1, self.config), phase.state_path(out, 2, self.config), state

    def test_best_between_snapshots_missing_or_corrupt(self):
        for damage in ("missing", "corrupt"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                best, newest, _ = self.fixture(out)
                best.unlink()
                if damage == "corrupt":
                    best.write_bytes(b"bad")
                # Alias is a separate directory entry, and still authenticates against the marker.
                for _ in range(2):
                    path, state = phase.recover(out, self.config)
                    self.assertEqual(path, newest)
                    self.assertEqual(state["best"]["step"], 1)
                    self.assertTrue(best.samefile(out/"best.pt"))
                if damage == "corrupt":
                    self.assertEqual(len(list(out.glob("*.corrupt-*"))), 1)
                (out/"best.pt").unlink()
                best.unlink()
                if damage == "corrupt":
                    best.write_bytes(b"bad")
                before = {p.name: p.read_bytes() for p in out.iterdir()}
                with self.assertRaisesRegex(ValueError, "passo 2 íntegro, melhor checkpoint indisponível"):
                    phase.recover(out, self.config)
                self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_corrupt_most_recent_is_not_rolled_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            _, newest, _ = self.fixture(out)
            newest.write_bytes(b"bad")  # corrupts latest.pt's inode too
            with self.assertRaisesRegex(ValueError, "Estado de treinamento mais recente inválido"):
                phase.recover(out, self.config)
            self.assertTrue(newest.samefile(out/"latest.pt"))
            self.assertEqual(load_checkpoint(out/"best.pt")["step"], 1)

    def test_hash_and_alias_publication_interruption(self):
        for where in ("checksum", "best.pt", "latest.pt", "final.pt"):
            with self.subTest(where=where), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                _, _, state = self.fixture(out)
                state["step"] = 3
                state["metrics"] = state["evaluation"] = [
                    *state["evaluation"], {**state["evaluation"][-1], "step": 3}]
                write, link = phase.durable_write, phase.link

                def write_or_fail(path, writer):
                    if where == "checksum" and path.suffix == ".sha256":
                        raise OSError("interrupção")
                    write(path, writer)

                def link_or_fail(src, path):
                    if path.name == where:
                        raise OSError("interrupção")
                    link(src, path)

                with patch.object(phase, "durable_write", side_effect=write_or_fail), \
                     patch.object(phase, "link", side_effect=link_or_fail), self.assertRaises(OSError):
                    phase.persist(out, state, self.config)
                for alias in ("best.pt", "latest.pt", "final.pt"):
                    (out/alias).unlink(missing_ok=True)
                for _ in range(2):
                    _, recovered = phase.recover(out, self.config)
                    self.assertEqual(recovered["step"], 2 if where == "checksum" else 3)
                    self.assertEqual(load_checkpoint(out/"best.pt")["step"], 1)
                    self.assertEqual((out/"final.pt").exists(), where != "checksum")

    def test_incompatible_code_and_corpus_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.fixture(out)
            for key in ("implementation_sha256", "fingerprint"):
                with self.assertRaisesRegex(ValueError, "incompatível"):
                    phase.recover(out, {**self.config, key: {}})

    def test_phase2_equivalence_and_deterministic_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, continuous, resumed = (Path(tmp)/name for name in ("old", "continuous", "resumed"))
            for path in (old, continuous, resumed):
                path.mkdir()

            fixed = phase.evaluate_fixed

            def evaluate(model, part, batch, seed, batches):
                return fixed(model, part, batch, seed, 4)

            with patch.object(phase.protocol, "evaluate_fixed", side_effect=evaluate), \
                 patch.object(phase, "evaluate_fixed", side_effect=evaluate):
                phase.protocol.run(*self.initialize(), self.parts, self.config, old, old)
                phase.run(*self.initialize(), self.parts, self.config, continuous, continuous)
                calls = 0
                update = phase.update

                def stop_once(*args):
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        raise OSError("interrupção")
                    return update(*args)

                with patch.object(phase, "update", side_effect=stop_once), self.assertRaises(OSError):
                    phase.run(*self.initialize(), self.parts, self.config, resumed, resumed)
                self.assertEqual(load_checkpoint(resumed/"latest.pt")["step"], 2)
                phase.run(*self.initialize(), self.parts, self.config, resumed, resumed, resume=True)

            reference = load_checkpoint(old/"final.pt")
            for directory in (continuous, resumed):
                state = load_checkpoint(directory/"final.pt")
                for key in ("model", "optimizer", "torch_rng", "train_rng", "evaluation", "best", "step"):
                    self.comparable(reference[key], state[key])

    def test_non_finite_adamw_is_not_persisted(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(phase, "evaluate_fixed", return_value=(2., 2.)):
            out = Path(tmp)
            update = phase.update

            def poison(model, optimizer, data, batch, rng):
                measured = update(model, optimizer, data, batch, rng)
                next(iter(optimizer.state.values()))["exp_avg"].fill_(float("inf"))
                return measured

            with patch.object(phase, "update", side_effect=poison), self.assertRaisesRegex(FloatingPointError, "AdamW"):
                phase.run(*self.initialize(), self.parts, self.config, out, out)
            self.assertEqual(load_checkpoint(out/"latest.pt")["step"], 0)
            self.assertFalse((out/"final.pt").exists())

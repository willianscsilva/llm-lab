import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from corpus import Partition
from corpus_manifest import CORPORA, MANIFESTS, digest, load_manifest, main
from generate import Vocabulary
from model import CausalTransformer, Config


class ManifestTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.docs = self.root / "local" / "documents"
        self.docs.mkdir(parents=True)
        self.characters = ["�", *(chr(i) for i in range(32, 132))]
        self.put("vocabulary.json", {"entries": self.characters})
        self.lock("vocabulary.sha256", ("vocabulary.json",))
        self.put("config.json", {"vocabulary_sha256": digest((self.root/"vocabulary.json").read_bytes())})
        self.rows = {}
        for key in "abcde":
            raw = (key * 140 + "\r\n").encode()
            (self.docs/(key+".txt")).write_bytes(raw)
            self.rows[key] = {"id": key, "sha256": digest(raw), "characters": 142}
        self.manifest("validation.json", "d")
        self.manifest("holdout.json", "e")
        for name, keys in zip(CORPORA, ("b", "ba", "bac")):
            self.manifest(name, keys)
        self.lock("manifests.sha256", MANIFESTS)

    def put(self, name, contents):
        (self.root / name).write_text(json.dumps(contents), encoding="utf-8")

    def lock(self, name, files):
        (self.root / name).write_text("".join(f"{digest((self.root/key).read_bytes())}  {key}\n" for key in files))

    def manifest(self, name, keys):
        items = [self.rows[key] for key in keys]
        data = {"documents": items, "characters": sum(r["characters"] for r in items)}
        if name in CORPORA:
            data["validation_sha256"] = digest((self.root/"validation.json").read_bytes())
        self.put(name, data)

    def test_fixed_vocabulary_order_and_windows(self):
        paths = sorted(self.docs.glob("*.txt"))
        before = [p.read_bytes() for p in paths]
        for name, keys in zip(CORPORA, ("b", "ba", "bac")):
            train, val, chars, _ = load_manifest(self.root / name)
            self.assertEqual([item[0] for item in train], list(keys))
            self.assertEqual(val, ["d"*140+"\r\n"])
            self.assertEqual(chars, self.characters)
            self.assertEqual(Vocabulary(chars).encode("à—"), [0, 0])
        model = CausalTransformer(Config(len(chars)))
        self.assertEqual((model.token.num_embeddings, model.head.out_features), (101, 101))
        part = Partition(train, Vocabulary(chars), 128)
        expected = [index*142+start for index in range(3) for start in range(14)]
        self.assertEqual(part.starts.tolist(), expected)
        self.assertEqual(part.sample(128, 8, torch.Generator().manual_seed(42))[0].shape, (8,128))
        self.assertEqual([p.read_bytes() for p in paths], before)

    def test_missing_and_changed_content(self):
        path = self.docs/"b.txt"
        path.write_text("c" * 142)
        with self.assertRaisesRegex(ValueError, "Integridade"):
            load_manifest(self.root / CORPORA[0])
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            load_manifest(self.root / CORPORA[0])

    def test_wrong_length(self):
        self.rows["b"]["characters"] = 141
        for name, keys in zip(CORPORA, ("b", "ba", "bac")):
            self.manifest(name, keys)
        self.lock("manifests.sha256", MANIFESTS)
        with self.assertRaisesRegex(ValueError, "Integridade"):
            load_manifest(self.root / CORPORA[0])

    def test_rejects_document_shorter_than_context_plus_target(self):
        with self.assertRaisesRegex(ValueError, "contexto"):
            load_manifest(self.root / CORPORA[0], context=142)

    def test_manifest_hash_common_validation_and_nesting(self):
        self.manifest(CORPORA[0], "a")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_manifest(self.root / CORPORA[0])
        self.manifest(CORPORA[0], "e")
        self.lock("manifests.sha256", MANIFESTS)
        with self.assertRaisesRegex(ValueError, "cumulativos"):
            load_manifest(self.root / CORPORA[0])
        self.manifest(CORPORA[0], "b")
        self.manifest("validation.json", "e")
        self.lock("manifests.sha256", MANIFESTS)
        with self.assertRaisesRegex(ValueError, "Validação comum"):
            load_manifest(self.root / CORPORA[0])

    def test_holdout_isolated_even_under_alias(self):
        self.rows["alias"] = {**self.rows["b"], "id": "alias"}
        self.manifest("holdout.json", ["alias"])
        self.lock("manifests.sha256", MANIFESTS)
        with self.assertRaisesRegex(ValueError, "Sobreposição"):
            load_manifest(self.root / CORPORA[0])
        with self.assertRaisesRegex(ValueError, "Selecione"):
            load_manifest(self.root / "holdout.json")

    def test_vocabulary_lock_prevents_silent_reordering(self):
        self.characters[1:3] = reversed(self.characters[1:3])
        self.put("vocabulary.json", {"entries": self.characters})
        self.lock("vocabulary.sha256", ("vocabulary.json",))
        with self.assertRaisesRegex(ValueError, "Vocabulário fixo incompatível"):
            load_manifest(self.root / CORPORA[2])

    def test_validation_command_has_no_training_entry_point(self):
        with patch.object(sys, "argv", ["corpus_manifest.py", str(self.root/CORPORA[0])]), \
             patch("train.main", side_effect=AssertionError("treinamento acionado")), redirect_stdout(io.StringIO()) as stdout:
            main()
        self.assertEqual(json.loads(stdout.getvalue())["vocabulary_size"], 101)

    def test_training_entry_uses_the_fixed_model_config(self):
        import train

        class BeforeTraining(Exception):
            pass

        for name in CORPORA:
            with self.subTest(name=name), patch.object(sys, "argv", ["train.py", "--manifest", str(self.root/name)]), \
                 patch("train.CausalTransformer", side_effect=BeforeTraining) as constructor, \
                 patch("train.torch.set_num_threads"), patch("train.torch.use_deterministic_algorithms"), \
                 patch("train.torch.manual_seed"):
                with self.assertRaises(BeforeTraining):
                    train.main()
                constructor.assert_called_once_with(Config(101))

    def test_resume_rejects_other_phase_or_changed_vocabulary_before_model(self):
        import train

        path = self.root / CORPORA[0]
        _, _, _, fingerprint = load_manifest(path)
        saved = {"step": 0, "seed": 42, "batch_size": 8, "threads": 2,
                 "config": {"context": 128, "vocab_size": 101},
                 "data_mode": "manifest", "manifest_sha256": fingerprint,
                 "vocabulary": self.characters[::-1]}
        for name, message in ((CORPORA[1], "O corpus difere"), (CORPORA[0], "Vocabulário do checkpoint")):
            with self.subTest(name=name), patch.object(sys, "argv", [
                "train.py", "--manifest", str(self.root / name), "--resume", "unused.pt",
            ]), patch("train.load_checkpoint", return_value=saved), patch("train.CausalTransformer") as constructor, \
                 patch("train.torch.set_num_threads"), patch("train.torch.use_deterministic_algorithms"), \
                 patch("train.torch.manual_seed"), redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as raised:
                    train.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, errors.getvalue())
                constructor.assert_not_called()

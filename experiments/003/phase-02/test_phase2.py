import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

import execute
from corpus import Partition
from corpus_manifest import load_manifest
from experiment_common import context_analysis, evaluate_fixed, study_prompts
from generate import Vocabulary, load_checkpoint
from model import Config


def historical_reference():
    path = Path("experiments/002/phase-04").resolve()
    sys.path.append(str(path))
    try:
        from run_training import evaluate_fixed as original_evaluate
        from analyze import context_analysis as original_context
        from context_prompts import study_prompts as original_prompts
        return original_evaluate, original_context, original_prompts
    finally:
        sys.path.remove(str(path))


class Phase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chars = load_checkpoint(execute.BASELINE)["vocabulary"]

    def setUp(self):
        self.config = {**execute.EXPERIMENT, "final_step":3, "snapshot_interval":3,
                       "eval4_interval":1, "eval64_interval":1, "batch_size":1,
                       "architecture":asdict(Config(101)), "vocabulary":self.chars,
                       "fingerprint":execute.EXPECTED}
        self.parts = (Partition(["A manhã"*21,"O homem"*21], Vocabulary(self.chars),128),)*2

    def init(self):
        return execute.initialize(self.chars,self.config)

    def compare(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a,b))
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a:
                self.compare(a[key],b[key])
        else:
            self.assertEqual(a,b)

    def test_shared_evaluation_prompts_and_rng_equal(self):
        original_evaluate, original_context, original_prompts = historical_reference()
        model, _, rng = self.init()
        initial = torch.get_rng_state(), rng.get_state()
        self.assertEqual(evaluate_fixed(model,self.parts[0],1,43,4),
                         original_evaluate(model,self.parts[0],1,43,4))
        self.assertTrue(model.training)
        vocab = Vocabulary(self.chars)
        study = study_prompts(vocab.ids,128)
        self.assertEqual(study,original_prompts(vocab.ids,128))
        with torch.inference_mode():
            model.eval()
            self.assertEqual(context_analysis(model,vocab,study),original_context(model,vocab,study))
        self.compare(initial[0],torch.get_rng_state())
        self.compare(initial[1],rng.get_state())

    def synthetic(self, model, optimizer, rng, step):
        losses = (2., 1., 1.5, 1.7)
        eval_rows = [{**execute.row(i,(1.,losses[i])), "best_step":int(i>0),
                      "best_validation_loss": 1. if i else 2.} for i in range(step+1)]
        return execute.capture(model,optimizer,rng,self.config,dict(
            step=step,metrics=eval_rows,evaluation=eval_rows,
            best={"step":int(step>0),"loss":1. if step else 2.},update_seconds=0.,elapsed_seconds=0.,
        ))

    def test_publication_interruptions_recover_best_without_aliases(self):
        for stage in ("checksum","best.pt","latest.pt","final.pt"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                model, optimizer, rng = self.init()
                first = execute.persist(output,self.synthetic(model,optimizer,rng,0),self.config,None)
                second = execute.persist(output,self.synthetic(model,optimizer,rng,1),self.config,first)
                third = execute.persist(output,self.synthetic(model,optimizer,rng,2),self.config,second)
                original = execute.save_atomic

                def interrupt(path, write):
                    if path.name == stage or stage == "checksum" and path.suffix == ".sha256":
                        raise OSError("falha simulada")
                    return original(path,write)

                with patch("execute.save_atomic",side_effect=interrupt), self.assertRaises(OSError):
                    execute.persist(output,self.synthetic(model,optimizer,rng,3),self.config,third)
                for name in ("latest.pt","best.pt","final.pt"):
                    (output/name).unlink(missing_ok=True)
                for _ in range(2):
                    _, recovered = execute.recover(output,self.config)
                    self.assertEqual(recovered["step"],2 if stage=="checksum" else 3)
                    self.assertEqual(load_checkpoint(output/"best.pt")["step"],1)
                    self.assertEqual((output/"final.pt").exists(),stage!="checksum")
                with self.assertRaisesRegex(ValueError,"Nenhum estado"):
                    execute.recover(output,{**self.config,"fingerprint":{"train":"outro"}})

    def test_deterministic_resume_after_interruption(self):
        with tempfile.TemporaryDirectory() as tmp, patch("execute.evaluate_fixed",return_value=(2.,2.)):
            a,b = (Path(tmp)/name for name in ("reference","interrupted"))
            for path in (a,b):
                path.mkdir()
            execute.run(*self.init(),self.parts,self.config,a,a)
            original = execute.update
            calls = 0

            def update(*args):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise OSError("interrupção")
                return original(*args)

            with patch("execute.update",side_effect=update), self.assertRaises(OSError):
                execute.run(*self.init(),self.parts,self.config,b,b)
            self.assertEqual(load_checkpoint(b/"latest.pt")["step"],2)
            execute.run(*self.init(),self.parts,self.config,b,b,resume=True)
            first, second = (load_checkpoint(path/"final.pt") for path in (a,b))
            for key in ("model","optimizer","torch_rng","train_rng","step","evaluation","best"):
                self.compare(first[key],second[key])

    def test_real_validation_windows_and_holdout(self):
        _, first, chars, _ = load_manifest(execute.PREPARATION/"corpus-5m.json")
        _, second, _, _ = load_manifest(execute.MANIFEST)
        vocab = Vocabulary(chars)
        self.assertEqual(execute.validation_windows(Partition(first,vocab,128)),
                         execute.validation_windows(Partition(second,vocab,128)))
        with self.assertRaisesRegex(ValueError,"Selecione"):
            load_manifest(execute.PREPARATION/"holdout.json")

    def test_historical_hashes_and_existing_destination(self):
        self.assertEqual(len(execute.historical_hashes()),38)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sentinel = p/"latest.pt"
            sentinel.write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError,"Diretório"):
                execute.preflight(execute.MANIFEST,execute.EXPECTED,[],self.config,p,p,False)
            self.assertEqual(sentinel.read_bytes(),b"preserve")

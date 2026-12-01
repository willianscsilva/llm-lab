import unittest
from difflib import SequenceMatcher
from random import Random

from execute import PHASE  # Makes the historical reference implementation importable.
from analyze import verbatim
from memorization import verbatim_batch


class MemorizationTests(unittest.TestCase):
    def assert_matches_reference(self, samples, documents):
        index = {name: SequenceMatcher(None, "", text, autojunk=False) for name, text in documents.items()}
        self.assertEqual(verbatim_batch(samples, documents), [verbatim(sample, index) for sample in samples])

    def test_exact_case_sensitive_and_across_documents(self):
        docs = {"first": "ABCDEF"*7, "second": "abcdef"*8, "end": "ABCDEF"+"uvwxyz"*8}
        self.assert_matches_reference(["abcdef"*7, "ABCDEF"*7+"uvwxyz"*7, "zzAB", "!"*32], docs)

    def test_random_small_examples_and_union_of_coverage(self):
        rng = Random(42)
        sample = "aiueo "*15
        docs = {"a": sample[:45], "b": sample[40:], "c": "xyz"*30}
        generated = ["".join(rng.choice("aiueo xyz") for _ in range(100)) for _ in range(25)]
        self.assert_matches_reference([sample, *generated], docs)

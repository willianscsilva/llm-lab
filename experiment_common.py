"""Shared deterministic evaluation and context diagnostics."""

import math
from collections import defaultdict
from statistics import mean
from pathlib import Path

import torch

from train import loss_on
from corpus_manifest import digest


def verify_checkpoint_manifests(manifests):
    checked = {}
    for manifest in manifests:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            expected, name = line.split(maxsplit=1)
            if digest(Path(name).read_bytes()) != expected:
                raise ValueError(f"SHA-256 divergente: {name}")
            checked[name] = expected
    return checked

def finite(value):
    if not math.isfinite(value):
        raise FloatingPointError("Loss não finita.")
    return value


@torch.inference_mode()
def evaluate_fixed(model, data, batch_size, seed, batches):
    was_training = model.training
    try:
        model.eval()
        rng = torch.Generator().manual_seed(seed)
        losses = [finite(loss_on(model, data, batch_size, rng).item()) for _ in range(batches)]
        return sum(losses[:4]) / 4, sum(losses) / batches
    finally:
        model.train(was_training)

HISTORICAL = (("O homem", "Na cidade"), ("O homem", "A mulher"), ("A manhã", "A noite"))
MATCHED = (
    ("O menino", "O médico", " estava com"),
    ("Na floresta", "Na montanha", " havia um"),
    ("O soldado", "Um pintor", " pegou a"),
    ("Ela", "Ele", " estava muito"),
)
PREFIXES = (("O menino", "O médico"), ("O soldado", "Um pintor"), ("Ela", "Ele"))
SUFFIXES = {
    8: " passou ",
    16: " chegou em casa ",
    32: " entrou na sala e ficou em pé ",
    64: " voltou para casa, abriu a porta da sala e encontrou sobre a mesa ",
    96: " acordou cedo, abriu a janela e viu que a chuva tinha parado. Depois saiu de casa para buscar ",
}


def study_prompts(vocabulary, context):
    def pair(left, right, suffix):
        assert len(left) == len(right)
        return {"prompts": [left + suffix, right + suffix], "suffix": suffix, "suffix_length": len(suffix)}

    study = {
        "historical": [{"prompts": list(pair)} for pair in HISTORICAL],
        "matched": [pair(*entry) for entry in MATCHED],
        "distance": [
            {"target_length": target, **pair(left, right, suffix)}
            for target, suffix in SUFFIXES.items()
            for left, right in PREFIXES
        ],
    }
    for entries in study.values():
        for entry in entries:
            for prompt in entry["prompts"]:
                assert len(prompt) <= context and set(prompt) <= vocabulary.keys()
    return study


def context_analysis(model, vocab, study):
    distributions, top = {}, {}
    groups = {}
    for group, entries in study.items():
        groups[group] = []
        for entry in entries:
            for prompt in entry["prompts"]:
                if prompt not in distributions:
                    tokens = torch.tensor([vocab.encode(prompt)])
                    probs = model(tokens)[0, -1].double().softmax(dim=-1)
                    distributions[prompt] = probs
                    values, indices = probs.topk(10)
                    top[prompt] = [
                        {"character": vocab.characters[index], "probability": value}
                        for index, value in zip(indices.tolist(), values.tolist())
                    ]
            p, q = (distributions[prompt] for prompt in entry["prompts"])
            mid = (p + q) / 2
            divergence = (torch.special.xlogy(p, p / mid).sum() + torch.special.xlogy(q, q / mid).sum()) / 2
            score = divergence.item()
            assert -1e-15 <= score <= math.log(2)
            groups[group].append({**entry, "jensen_shannon_nats": max(0.0, score)})
    distances = defaultdict(list)
    for row in groups["distance"]:
        distances[row["target_length"]].append(row["jensen_shannon_nats"])
    return {"pairs": groups, "top_10": top,
            "distance_means": {target: mean(values) for target, values in distances.items()}}

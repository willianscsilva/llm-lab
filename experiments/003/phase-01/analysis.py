"""Post-training evaluations and complete controlled generations."""

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from execute import (BASELINE, MANIFEST, OUTPUT, PHASE, csv_file, digest, evaluate_fixed,
                     json_file, load_manifest, require)
from analyze import context_analysis
from context_prompts import study_prompts
from corpus import Partition
from generate import Vocabulary, generate, load_checkpoint
from memorization import verbatim_batch
from model import CausalTransformer, Config


PROMPTS = ("A manhã", "Era uma vez", "O homem", "Na cidade", "A ciência", "O Brasil", "A história", "A tecnologia")
HISTORICAL = Path("experiments/002/phase-04")
OLD_PATHS = {0: BASELINE, 19500: Path("checkpoints/experiment-002-phase4/best.pt"),
             20000: Path("checkpoints/experiment-002-phase4/final.pt")}


def historic_documents():
    config = json.loads((HISTORICAL/"config.json").read_text())
    corpora = {"train002": {}, "validation002": {}, "external002": {}}
    for name, expected in config["document_sha256"].items():
        raw = (Path("data/experiment-002")/name).read_bytes()
        require(digest(raw) == expected, f"Documento histórico divergente: {name}")
        corpora[name.split("/")[0]+"002"][name] = raw.decode("utf-8")
    for name, expected in config["external_sha256"].items():
        path = Path(name)
        raw = path.read_bytes()
        require(digest(raw) == expected, f"Documento externo divergente: {path.name}")
        corpora["external002"][path.name] = raw.decode("utf-8")
    return corpora


def validate_matcher(corpora):
    samples = {}
    for line in (HISTORICAL/"samples.txt").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(\d+) \| [^|]+ \| 200 caracteres \| seed (\d+) \| temperatura 0,8 \| (.+?) → (.*)", line)
        if match:
            step, seed, prompt, sample = match.groups()
            samples[int(step), int(seed), prompt] = json.loads(sample)
    rows = list(csv.DictReader((HISTORICAL/"memorization.csv").open(encoding="utf-8")))
    for split in ("train", "validation", "external"):
        selected = [r for r in rows if r["split"] == split]
        actual = verbatim_batch([samples[int(r["step"]), int(r["seed"]), r["prompt"]] for r in selected],
                                 corpora[split+"002"])
        for observed, expected in zip(actual, selected, strict=True):
            require(observed == {"longest_chars": int(expected["longest_chars"]),
                                 "document": expected["document"], "longest_text": expected["longest_text"],
                                 "covered_fraction_32": float(expected["covered_fraction_32"])},
                    f"Correspondência histórica divergente: {split}, {expected['step']}.")
    return len(rows)


def summarized(matches):
    groups = defaultdict(list)
    for row in matches:
        groups[row["step"], row["split"]].append(row)
    result = []
    for (step, split), rows in groups.items():
        summary = {"step": step, "split": split, "samples": len(rows)}
        for field in ("longest_chars", "covered_fraction_32"):
            values = [row[field] for row in rows]
            summary[field] = {"mean": mean(values), "median": median(values), "max": max(values)}
        result.append(summary)
    return result


@torch.inference_mode()
def main():
    started = perf_counter()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    config = json.loads((PHASE/"config.json").read_text())
    report = json.loads((PHASE/"preflight.json").read_text())
    done = json.loads((PHASE/"completion.json").read_text())
    require(done["reason"] == "budget_complete" and done["last_valid_step"] == 20000,
            "A fase ainda não concluiu o orçamento.")
    train_docs, val_docs, chars, fingerprint = load_manifest(MANIFEST)
    require(config["fingerprint"] == fingerprint and config["vocabulary"] == chars, "Dados divergentes.")
    historical = historic_documents()
    count_verified = validate_matcher(historical)
    vocab = Vocabulary(chars)
    partitions = {name: Partition(list(docs.values()), vocab, 128) for name, docs in historical.items()}
    partitions["validation003"] = Partition(val_docs, vocab, 128)
    seeds = {"train002": 44, "validation002": 43, "external002": 45, "validation003": 43}
    corpora = {name: historical[name] for name in ("validation002", "external002")}
    for name, path, docs in (("train003", MANIFEST, train_docs), ("validation003", MANIFEST.parent/"validation.json", val_docs)):
        rows = json.loads(path.read_text())["documents"]
        corpora[name] = {row["id"]: text for row, text in zip(rows, docs, strict=True)}

    paths = {step: OUTPUT/f"model-{step:05d}.pt" for step in range(0, 20001, 2500)}
    best = done["best"]["step"]
    if best not in paths:
        paths[best] = OUTPUT/"best.pt"
    files = [*sorted(OUTPUT.glob("*.pt"))]
    for key, expected in report["historical_checkpoint_sha256"].items():
        require(digest(Path(key).read_bytes()) == expected, f"Checkpoint histórico divergente: {key}")
    hashes = {str(path): digest(path.read_bytes()) for path in files}
    require(hashes[str(OUTPUT/"best.pt")] == hashes[str(paths[best])], "Alias best divergente.")
    require(all(hashes[str(OUTPUT/name)] == hashes[str(paths[20000])] for name in ("latest.pt","final.pt")),
            "Alias final divergente.")
    (PHASE/"checkpoints.sha256").write_text("".join(f"{value}  {path}\n" for path,value in hashes.items()), encoding="utf-8")
    metrics, samples, context = [], [], {}
    model = CausalTransformer(Config(**config["architecture"])).eval()
    selected = {0, best, 20000}
    study = study_prompts(vocab.ids, 128)
    for experiment, checkpoints in (("003", paths), ("002", OLD_PATHS)):
        for step, path in sorted(checkpoints.items()):
            saved = load_checkpoint(path)
            require(saved["vocabulary"] == chars and saved["config"] == config["architecture"] and saved["step"] == step,
                    f"Checkpoint incompatível: {path}")
            model.load_state_dict(saved["model"])
            for split, data in partitions.items():
                _, loss = evaluate_fixed(model, data, 8, seeds[split], 64)
                if experiment == "003" and split == "validation003":
                    require(loss == saved["evaluation"][-1]["validation_loss"], "Validação 003 não reproduzida.")
                metrics.append(dict(experiment=experiment, step=step, split=split,
                                    seed=seeds[split], batches=64, loss=loss, perplexity=math.exp(loss)))
            if experiment == "003":
                settings = [(40, 42)]
                if step in selected:
                    settings += [(200, seed) for seed in (42, 123, 2026)]
                    context[step] = context_analysis(model, vocab, study)
                for length, seed in settings:
                    for prompt in PROMPTS:
                        continuation = generate(model, vocab, prompt, length, seed, 0.8)[len(prompt):]
                        require(len(continuation) == length, "Comprimento inesperado da geração.")
                        samples.append(dict(step=step, length=length, seed=seed, temperature=.8,
                                            prompt=prompt, continuation=continuation))
            print(f"Avaliação {experiment} concluída no passo {step}.", flush=True)
    csv_file(PHASE/"comparative-64.csv", metrics)
    with (PHASE/"samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False)+"\n")
    json_file(PHASE/"context.json", context)
    long = [sample for sample in samples if sample["length"] == 200]
    matches = []
    for split, docs in corpora.items():
        rows = verbatim_batch([s["continuation"] for s in long], docs)
        for sample, row in zip(long, rows, strict=True):
            matches.append({**{k:v for k,v in sample.items() if k != "continuation"}, "split": split, **row})
    csv_file(PHASE/"memorization.csv", matches)
    json_file(PHASE/"report.json", {
        **done, "analysis_seconds": perf_counter()-started, "memorization": summarized(matches),
        "historical_matches_reproduced": count_verified, "generated_samples": len(samples),
        "checkpoints": hashes, "historical_sha256_verified": len(report["historical_checkpoint_sha256"]),
        "holdout_text_loaded": False,
    })


if __name__ == "__main__":
    main()

"""Evaluate phase 3 and compare the three runs on shared references."""

import csv
import importlib.util
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from corpus import Partition
from execute import (MANIFEST, MERGE, OUTPUT, PHASE, PHASE1, PHASE2, csv_file, digest,
                     historical_hashes, json_file, load_manifest, require, state_path)
from experiment_common import context_analysis, evaluate_fixed, study_prompts
from generate import Vocabulary, generate, load_checkpoint
from model import CausalTransformer, Config


PROMPTS = ("A manhã", "Era uma vez", "O homem", "Na cidade", "A ciência", "O Brasil", "A história", "A tecnologia")
HISTORICAL = Path("experiments/002/phase-04")
SEEDS = {"train002": 44, "validation002": 43, "external002": 45, "validation003": 43}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def historic_documents():
    config = read_json(HISTORICAL / "config.json")
    corpora = {name: {} for name in ("train002", "validation002", "external002")}
    for name, expected in config["document_sha256"].items():
        raw = (Path("data/experiment-002") / name).read_bytes()
        require(digest(raw) == expected, f"Documento histórico divergente: {name}")
        corpora[name.split("/")[0]+"002"][name] = raw.decode("utf-8")
    for name, expected in config["external_sha256"].items():
        path = Path(name)
        raw = path.read_bytes()
        require(digest(raw) == expected, f"Documento externo divergente: {path.name}")
        corpora["external002"][path.name] = raw.decode("utf-8")
    return corpora


def corpus_rows(path, documents):
    return {row["id"]: text for row, text in zip(read_json(path)["documents"], documents, strict=True)}


def compare_curves():
    phases = ("phase1", "phase2", "phase3")
    series = {label: read_csv(directory / "evaluation-64.csv")
              for label, directory in zip(phases, (PHASE1, PHASE2, PHASE), strict=True)}
    output = []
    wins = dict.fromkeys(phases, 0)
    ties = 0
    for index, step in enumerate(range(0, 20001, 500)):
        points = {phase: series[phase][index] for phase in phases}
        require(all(int(point["step"]) == step for point in points.values()), "Curvas desalinhadas.")
        losses = {phase: float(point["validation_loss"]) for phase, point in points.items()}
        winners = [phase for phase in phases if losses[phase] == min(losses.values())]
        if len(winners) == 1:
            wins[winners[0]] += 1
        else:
            ties += 1
        row = {"step": step, "lower_loss": ";".join(winners)}
        for phase, loss in losses.items():
            point = points[phase]
            row[f"{phase}_loss"] = loss
            row[f"{phase}_perplexity"] = float(point["validation_perplexity"])
            row[f"{phase}_gap"] = float(point["gap"])
            row[f"{phase}_gain_2500"] = (
                float(series[phase][index-5]["validation_loss"]) - loss if step and step % 2500 == 0 else None
            )
        for older, newer in (("phase1", "phase2"), ("phase1", "phase3"), ("phase2", "phase3")):
            difference = losses[newer] - losses[older]
            row[f"{newer}_minus_{older}"] = difference
            row[f"{newer}_relative_to_{older}_pct"] = 100 * difference / losses[older]
        output.append(row)
    require(all(len(rows) == len(output) for rows in series.values()), "Extensões das curvas divergentes.")
    csv_file(PHASE / "phase-curves.csv", output)
    return {"win_counts_excluding_ties": wins, "ties": ties, "evaluations": len(output)}


def checkpoint_inventory(config, best):
    paths = {step: state_path(OUTPUT, step, config) for step in range(0, 20001, 2500)}
    paths[best] = state_path(OUTPUT, best, config)
    hashes = {}
    for step in range(0, 20001, 500):
        path = state_path(OUTPUT, step, config)
        hashed = digest(path.read_bytes())
        require(hashed == path.with_suffix(".sha256").read_text().strip(), f"SHA-256 divergente: {path.name}")
        hashes[str(path)] = hashed
    for name, step in (("best.pt", best), ("latest.pt", 20000), ("final.pt", 20000)):
        alias = OUTPUT / name
        hashed = digest(alias.read_bytes())
        require(hashed == hashes[str(paths[step])], f"Alias divergente: {name}")
        hashes[str(alias)] = hashed
    (PHASE / "checkpoints.sha256").write_text(
        "".join(f"{value}  {name}\n" for name, value in sorted(hashes.items())), encoding="ascii"
    )
    return paths, hashes


def historic_comparison():
    archive = read_csv(PHASE2 / "comparative-64.csv")
    selections = {"002": {0, 19500, 20000}}
    for label, directory in (("003-phase1", PHASE1), ("003-phase2", PHASE2)):
        done = read_json(directory / "completion.json")
        selections[label] = {0, done["best"]["step"], done["last_valid_step"]}
    metrics = [r for r in archive if int(r["step"]) in selections[r["experiment"]]]
    for label, steps in selections.items():
        for step in steps:
            rows = [r for r in metrics if r["experiment"] == label and int(r["step"]) == step]
            require(len(rows) == len(SEEDS) and {r["split"] for r in rows} == SEEDS.keys()
                    and all(int(r["batches"]) == 64 and int(r["seed"]) == SEEDS[r["split"]] for r in rows),
                    f"Avaliação incompatível: {label}, passo {step}")
    return metrics


def distributions(model, vocab, study):
    prompts = dict.fromkeys(prompt for rows in study.values() for row in rows for prompt in row["prompts"])
    return {prompt: model(torch.tensor([vocab.encode(prompt)]))[0, -1].double().softmax(dim=-1).tolist()
            for prompt in prompts}


def context_comparison(results):
    previous = [read_json(d / "context.json") for d in (PHASE1, PHASE2)]
    done = [read_json(d / "completion.json") for d in (PHASE1, PHASE2, PHASE)]
    rows = []
    for phase, context, completion in zip(("phase1", "phase2", "phase3"), [*previous, results], done, strict=True):
        roles = {"initial": 0, "best": completion["best"]["step"], "final": completion["last_valid_step"]}
        for role, step in roles.items():
            item = context[str(step)] if phase != "phase3" else context[step]
            grouped = defaultdict(list)
            for group, entries in item["pairs"].items():
                for row in entries:
                    grouped[f"distance_{row['target_length']}" if group == "distance" else group].append(
                        row["jensen_shannon_nats"])
            rows.extend({"phase": phase, "role": role, "step": step, "group": group, "mean_js_nats": mean(scores)}
                        for group, scores in grouped.items())
    csv_file(PHASE / "context-comparison.csv", rows)


def memory_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["step"], row["split"]].append(row)
    return [{"step": step, "split": split, "samples": len(items),
             **{field: {"mean": mean(row[field] for row in items), "median": median(row[field] for row in items),
                        "max": max(row[field] for row in items)}
                for field in ("longest_chars", "covered_fraction_32")}}
            for (step, split), items in groups.items()]


def memorization(samples, previous, corpora, shared_reference):
    spec = importlib.util.spec_from_file_location("historical_memorization", PHASE1 / "memorization.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def compare(items, split, documents):
        matches = module.verbatim_batch([s["continuation"] for s in items], documents)
        return [{**{k: v for k, v in sample.items() if k != "continuation"}, "split": split, **match}
                for sample, match in zip(items, matches, strict=True)]

    long_samples = [s for s in samples if s["length"] == 200]
    matches = [row for split, docs in corpora.items() for row in compare(long_samples, split, docs)]
    csv_file(PHASE / "memorization.csv", matches)
    shared = {}
    for label, source in zip(("phase1", "phase2", "phase3"), [*previous, samples], strict=True):
        final = [s for s in source if s["step"] == 20000 and s["length"] == 200]
        shared[label] = [{"phase": label, **row} for row in compare(final, "train003-phase1", shared_reference)]
    archived = read_csv(PHASE2 / "memorization-common-train.csv")
    require([{k: str(v) for k, v in r.items()} for r in shared["phase1"]+shared["phase2"]] == archived,
            "Referência de memorização das duas primeiras fases divergente.")
    csv_file(PHASE / "memorization-common-train.csv", [row for group in shared.values() for row in group])
    return memory_summary(matches), {label: memory_summary(rows) for label, rows in shared.items()}


@torch.inference_mode()
def main():
    started = perf_counter()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    config = read_json(PHASE / "config.json")["science"]
    preflight = read_json(PHASE / "preflight.json")
    completion = read_json(PHASE / "completion.json")
    require(completion["reason"] == "budget_complete" and completion["last_valid_step"] == 20000,
            "Orçamento ainda não concluído.")
    subprocess.run(["git", "diff", "--quiet", MERGE, "--", str(PHASE1), str(PHASE2), str(HISTORICAL),
                    str(MANIFEST.parent), "data"], check=True)
    require(historical_hashes() == preflight["historical_checkpoint_sha256"], "Checkpoints históricos divergentes.")
    train_docs, validation, chars, fingerprint = load_manifest(MANIFEST)
    require(fingerprint == config["fingerprint"] and chars == config["vocabulary"], "Dados divergentes.")
    train1, _, _, _ = load_manifest(MANIFEST.with_name("corpus-5m.json"))
    vocab = Vocabulary(chars)
    historical = historic_documents()
    partitions = {split: Partition(list(docs.values()), vocab, 128) for split, docs in historical.items()}
    partitions["validation003"] = Partition(validation, vocab, 128)
    corpora = {"train003-phase3": corpus_rows(MANIFEST, train_docs),
               "validation003": corpus_rows(MANIFEST.with_name("validation.json"), validation),
               "validation002": historical["validation002"], "external002": historical["external002"]}
    best = completion["best"]["step"]
    paths, hashes = checkpoint_inventory(config, best)
    model = CausalTransformer(Config(**config["architecture"])).eval()
    selected = {0, best, 20000}
    study = study_prompts(vocab.ids, 128)
    previous_samples = [read_jsonl(d / "samples.jsonl") for d in (PHASE1, PHASE2)]
    previous_context = [read_json(d / "context.json")["0"] for d in (PHASE1, PHASE2)]
    metrics = historic_comparison()
    samples, context, full = [], {}, {}
    for step, path in sorted(paths.items()):
        saved = load_checkpoint(path)
        require(saved["experiment"] == config and saved["step"] == step, f"Checkpoint incompatível: {path.name}")
        model.load_state_dict(saved["model"])
        for split, part in partitions.items():
            seed = SEEDS[split]
            _, loss = evaluate_fixed(model, part, 8, seed, 64)
            if split == "validation003":
                require(loss == saved["evaluation"][-1]["validation_loss"], "Validação comum divergente.")
            if step == 0:
                require(all(loss == float(row["loss"]) for row in metrics
                            if row["split"] == split and row["step"] == "0"), f"Loss inicial divergente: {split}")
            metrics.append(dict(experiment="003-phase3", step=step, split=split, seed=seed, batches=64,
                                loss=loss, perplexity=math.exp(loss), source="phase3_evaluation"))
        settings = [(40, 42)]
        if step in selected:
            settings += [(200, seed) for seed in (42, 123, 2026)]
            context[step] = context_analysis(model, vocab, study)
            full[step] = distributions(model, vocab, study)
            if step == 0:
                require(all(json.loads(json.dumps(context[step])) == prior for prior in previous_context),
                        "Diagnóstico inicial divergente.")
        local = []
        for length, seed in settings:
            for prompt in PROMPTS:
                continuation = generate(model, vocab, prompt, length, seed, .8)[len(prompt):]
                require(len(continuation) == length, "Comprimento de geração divergente.")
                local.append(dict(step=step, length=length, seed=seed, temperature=.8,
                                  prompt=prompt, continuation=continuation))
        if step == 0:
            require(all(local == [s for s in prior if s["step"] == 0] for prior in previous_samples),
                    "Gerações iniciais divergentes.")
        samples.extend(local)
        print(f"Avaliação comparativa e geração concluídas no passo {step}.", flush=True)
    csv_file(PHASE / "comparative-64.csv", metrics)
    curves = compare_curves()
    with (PHASE / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    json_file(PHASE / "context.json", context)
    json_file(PHASE / "context-distributions.json", {"vocabulary": chars, "distributions": full})
    context_comparison(context)
    memory, common = memorization(samples, previous_samples, corpora,
                                 corpus_rows(MANIFEST.with_name("corpus-5m.json"), train1))
    require(historical_hashes() == preflight["historical_checkpoint_sha256"], "Checkpoints históricos divergentes.")
    json_file(PHASE / "report.json", {
        **completion, "analysis_seconds": perf_counter()-started, "aligned_curves": curves,
        "checkpoints": hashes, "historical_checkpoint_count": len(preflight["historical_checkpoint_sha256"]),
        "common_windows_sha256": preflight["common_windows_sha256"], "holdout_text_loaded": False,
        "initial_samples_identical": 32, "initial_context_identical": True, "initial_losses_identical": 4,
        "reproduced_shared_memorization_rows": 48, "generated_samples": len(samples),
        "memorization": memory, "memorization_common_train": common,
        "tokens_per_second": 20480000 / completion["update_seconds"],
    })


if __name__ == "__main__":
    main()

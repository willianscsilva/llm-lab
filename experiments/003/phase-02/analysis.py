"""Evaluate phase 2 on the shared windows and archive its generations."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from execute import (MANIFEST, OUTPUT, PHASE, PHASE1, csv_file, digest, historical_hashes,
                     json_file, load_manifest, require, state_path)
from experiment_common import context_analysis, evaluate_fixed, study_prompts
from corpus import Partition
from generate import Vocabulary, generate, load_checkpoint
from model import CausalTransformer, Config

sys.path.append(str(PHASE1.resolve()))
from memorization import verbatim_batch

PROMPTS = ("A manhã", "Era uma vez", "O homem", "Na cidade", "A ciência", "O Brasil", "A história", "A tecnologia")
HISTORICAL = Path("experiments/002/phase-04")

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


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def corpus_rows(path, documents):
    rows = json.loads(path.read_text())["documents"]
    return {row["id"]: text for row,text in zip(rows,documents,strict=True)}


def compare_curves():
    first, second = map(csv_rows,(PHASE1/"evaluation-64.csv",PHASE/"evaluation-64.csv"))
    output = []
    for index,(a,b) in enumerate(zip(first,second,strict=True)):
        require(a["step"] == b["step"],"Passos da validação comum divergentes.")
        loss1,loss2 = float(a["validation_loss"]),float(b["validation_loss"])
        step = int(a["step"])
        snapshot_gain = step > 0 and step % 2500 == 0
        output.append({"step":step,"phase1_validation_loss":loss1,"phase2_validation_loss":loss2,
                       "phase2_minus_phase1":loss2-loss1,"phase1_gap":float(a["gap"]),"phase2_gap":float(b["gap"]),
                       "phase1_gain_2500":float(first[index-5]["validation_loss"])-loss1 if snapshot_gain else None,
                       "phase2_gain_2500":float(second[index-5]["validation_loss"])-loss2 if snapshot_gain else None})
    csv_file(PHASE/"phase-curves.csv",output)


def training_resources():
    segments = {}
    for name in ("training-time.txt","resume-time.txt"):
        path = PHASE/name
        if path.exists():
            text = path.read_text(encoding="utf-8")
            elapsed = next(line.rsplit("): ",1)[1] for line in text.splitlines() if "Elapsed (wall clock)" in line)
            rss = next(int(line.rsplit(": ",1)[1]) for line in text.splitlines() if "Maximum resident set size" in line)
            seconds = sum(float(part)*60**index for index,part in enumerate(reversed(elapsed.split(":"))))
            segments[name] = {"wall_seconds":seconds,"peak_rss_kib":rss}
    return {"segments":segments,"wall_seconds":sum(s["wall_seconds"] for s in segments.values()),
            "peak_rss_kib":max(s["peak_rss_kib"] for s in segments.values())}


@torch.inference_mode()
def main():
    started = perf_counter()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    config = json.loads((PHASE/"config.json").read_text())
    preflight = json.loads((PHASE/"preflight.json").read_text())
    done = json.loads((PHASE/"completion.json").read_text())
    require(done["reason"] == "budget_complete" and done["last_valid_step"] == 20000,
            "A fase ainda não concluiu o orçamento.")
    require(historical_hashes() == preflight["historical_checkpoint_sha256"],"Checkpoints históricos divergentes.")
    train_docs, val_docs, chars, fingerprint = load_manifest(MANIFEST)
    require(config["fingerprint"] == fingerprint and config["vocabulary"] == chars,"Dados divergentes.")
    train1, val1, chars1, _ = load_manifest(MANIFEST.parent/"corpus-5m.json")
    require(val_docs == val1 and chars == chars1,"Validação comum divergente.")
    vocab = Vocabulary(chars)
    del val1
    historical = historic_documents()
    partitions = {name:Partition(list(docs.values()),vocab,128) for name,docs in historical.items()}
    partitions["validation003"] = Partition(val_docs,vocab,128)
    seeds = {"train002":44,"validation002":43,"external002":45,"validation003":43}
    corpora = {name:historical[name] for name in ("validation002","external002")}
    corpora["train003-phase2"] = corpus_rows(MANIFEST,train_docs)
    corpora["validation003"] = corpus_rows(MANIFEST.parent/"validation.json",val_docs)

    comparison1 = csv_rows(PHASE1/"comparative-64.csv")
    initial = {row["split"]:float(row["loss"]) for row in comparison1
               if row["experiment"]=="003" and row["step"]=="0"}
    require(len(initial)==4,"Avaliação histórica inicial incompleta.")
    done1 = json.loads((PHASE1/"completion.json").read_text())
    selected1 = {"0",str(done1["best"]["step"]),str(done1["last_valid_step"])}
    metrics = [{**row,"experiment":"003-phase1" if row["experiment"]=="003" else "002","source":"phase1_archive"}
               for row in comparison1 if row["experiment"]=="002" or row["step"] in selected1]
    samples1 = jsonl(PHASE1/"samples.jsonl")
    starting_samples = [row for row in samples1 if row["step"]==0]
    initial_context = json.loads((PHASE1/"context.json").read_text())["0"]

    paths = {step:OUTPUT/f"model-{step:05d}.pt" for step in range(0,20001,2500)}
    best = done["best"]["step"]
    paths.setdefault(best,state_path(OUTPUT,best,config))
    files = set(paths.values()) | {OUTPUT/name for name in ("best.pt","latest.pt","final.pt")}
    hashes = {str(path):digest(path.read_bytes()) for path in sorted(files)}
    for path in paths.values():
        require(hashes[str(path)] == path.with_suffix(".sha256").read_text().strip(),
                f"SHA-256 divergente: {path.name}")
    require(hashes[str(OUTPUT/"best.pt")] == hashes[str(paths[best])],"Alias best divergente.")
    require(all(hashes[str(OUTPUT/name)] == hashes[str(paths[20000])] for name in ("latest.pt","final.pt")),
            "Alias final divergente.")
    (PHASE/"checkpoints.sha256").write_text("".join(f"{value}  {name}\n" for name,value in hashes.items()))
    model = CausalTransformer(Config(**config["architecture"])).eval()
    selected = {0,best,20000}
    study = study_prompts(vocab.ids,128)
    samples, context = [], {}
    for step,path in sorted(paths.items()):
        saved = load_checkpoint(path)
        require(saved["experiment"] == config and saved["step"] == step, f"Checkpoint incompatível: {path.name}")
        model.load_state_dict(saved["model"])
        for split, part in partitions.items():
            _,loss = evaluate_fixed(model,part,8,seeds[split],64)
            if split == "validation003":
                require(loss == saved["evaluation"][-1]["validation_loss"],"Validação da fase 2 não reproduzida.")
            if step == 0:
                require(loss == initial[split],f"Loss inicial divergente: {split}")
            metrics.append(dict(experiment="003-phase2",step=step,split=split,seed=seeds[split],
                                batches=64,loss=loss,perplexity=math.exp(loss),source="phase2_evaluation"))
        settings = [(40,42)]
        if step in selected:
            settings += [(200,seed) for seed in (42,123,2026)]
            result = context_analysis(model,vocab,study)
            context[step] = result
            if step == 0:
                require(json.loads(json.dumps(result)) == initial_context,"Sensibilidade inicial divergente.")
        local = []
        for length,seed in settings:
            for prompt in PROMPTS:
                continuation = generate(model,vocab,prompt,length,seed,.8)[len(prompt):]
                require(len(continuation)==length,"Comprimento de geração divergente.")
                local.append(dict(step=step,length=length,seed=seed,temperature=.8,prompt=prompt,continuation=continuation))
        if step == 0:
            require(local == starting_samples,"Gerações iniciais divergentes.")
        samples.extend(local)
        print(f"Avaliação da fase 2 concluída no passo {step}.",flush=True)
    csv_file(PHASE/"comparative-64.csv",metrics)
    compare_curves()
    with (PHASE/"samples.jsonl").open("w",encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample,ensure_ascii=False)+"\n")
    json_file(PHASE/"context.json",context)

    long = [sample for sample in samples if sample["length"] == 200]
    matches = []
    for split,documents in corpora.items():
        for sample,match in zip(long,verbatim_batch([s["continuation"] for s in long],documents),strict=True):
            matches.append({**{k:v for k,v in sample.items() if k!="continuation"},"split":split,**match})
    csv_file(PHASE/"memorization.csv",matches)
    shared = []
    reference = corpus_rows(MANIFEST.parent/"corpus-5m.json",train1)
    for phase, source in (("phase1",samples1),("phase2",samples)):
        final = [row for row in source if row["step"]==20000 and row["length"]==200]
        for row,match in zip(final,verbatim_batch([s["continuation"] for s in final],reference),strict=True):
            shared.append({"phase":phase,**{k:v for k,v in row.items() if k!="continuation"},
                           "split":"train003-phase1",**match})
    csv_file(PHASE/"memorization-common-train.csv",shared)
    require(historical_hashes() == preflight["historical_checkpoint_sha256"],"Checkpoints históricos divergentes.")
    interruption = PHASE/"interruption.json"
    json_file(PHASE/"report.json",{
        **done,"analysis_seconds":perf_counter()-started,"memorization":summarized(matches),
        "memorization_common_train":{phase:summarized([r for r in shared if r["phase"]==phase])
                                      for phase in ("phase1","phase2")},
        "initial_samples_identical":len(starting_samples),"initial_context_identical":True,
        "initial_losses_identical":len(initial),"generated_samples":len(samples),
        "checkpoints":hashes,"historical_sha256_verified":len(preflight["historical_checkpoint_sha256"]),
        "holdout_text_loaded":False,"training_resources":training_resources(),
        "interruption":json.loads(interruption.read_text()) if interruption.exists() else None,
    })


if __name__ == "__main__":
    main()

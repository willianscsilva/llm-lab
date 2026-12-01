"""Deterministic training for one locked Corpus Lab phase."""

import argparse
import csv
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from corpus import Partition
from corpus_manifest import digest, load_manifest, locked
from generate import Vocabulary, load_checkpoint
from model import CausalTransformer, Config
from train import loss_on

sys.path.append(str(Path(__file__).resolve().parents[2] / "002/phase-04"))
from run_training import evaluate_fixed, verify_hashes


PHASE = Path("experiments/003/phase-01")
OUTPUT = Path("checkpoints/experiment-003-phase1")
PREPARATION = PHASE.parent / "preparation"
BASELINE = Path("checkpoints/experiment-002-0000.pt")
MANIFEST = PREPARATION / "corpus-5m.json"
EXPECTED = {
    "train": "393cb848f1331beb24572900d3d4528b5a80f51adfeb058437eb2223d619ed5c",
    "validation": "d262c6281e18a64ced4069aa6611117d76d970e44245b63157cf3aea44ac335b",
    "vocabulary": "69854c4f1a057629acbaa02e881579cdda4916332c3dbd505b593a897d6db694",
}
EXPERIMENT = {"seed": 42, "threads": 2, "batch_size": 8, "learning_rate": 3e-4,
              "final_step": 20000, "eval4_interval": 250, "eval64_interval": 500, "snapshot_interval": 2500,
              "train_eval_seed": 44, "validation_eval_seed": 43, "device": "cpu", "optimizer": "AdamW"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def initialize(characters, settings):
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    torch.use_deterministic_algorithms(True)
    rng = torch.Generator().manual_seed(settings["seed"])
    model = CausalTransformer(Config(len(characters)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    return model, optimizer, rng


def finite_tensors(tensors, name):
    if not all(torch.isfinite(tensor).all().item() for tensor in tensors):
        raise FloatingPointError(f"{name} não finito(s).")


def update(model, optimizer, data, batch_size, rng):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = loss_on(model, data, batch_size, rng)
    measured = loss.item()
    if not math.isfinite(measured):
        raise FloatingPointError("Loss do minibatch não finita.")
    loss.backward()
    finite_tensors((p.grad for p in model.parameters()), "Gradientes")
    optimizer.step()
    finite_tensors(model.parameters(), "Parâmetros")
    return measured


def save_atomic(path, write):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def json_file(path, data):
    save_atomic(path, lambda temp: temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf-8"))


def csv_file(path, rows):
    def write(temp):
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if rows:
        save_atomic(path, write)


def link(source, destination):
    save_atomic(destination, lambda temp: os.link(source, temp))


def best_result(best, step, loss):
    return {"step": step, "loss": loss} if best is None or loss < best["loss"] else best


def capture(model, optimizer, rng, config, progress):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "train_rng": rng.get_state(),
            "config": config["architecture"], "vocabulary": config["vocabulary"],
            "experiment": config, **progress}


def restore(saved, model, optimizer, rng, config):
    require(saved["experiment"] == config, "Configuração científica incompatível com a retomada.")
    require(saved["vocabulary"] == config["vocabulary"] and saved["config"] == config["architecture"],
            "Vocabulário ou arquitetura incompatível.")
    step = saved["step"]
    require(0 <= step <= config["final_step"] and step % config["eval64_interval"] == 0,
            "Passo de retomada inválido.")
    require(saved["metrics"][-1]["step"] == saved["evaluation"][-1]["step"] == step
            and saved["best"]["step"] <= step, "Histórico do checkpoint incompatível.")
    require(saved["optimizer"]["param_groups"] == optimizer.state_dict()["param_groups"],
            "Hiperparâmetros gravados do AdamW incompatíveis.")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    finite_tensors(model.parameters(), "Parâmetros do checkpoint")
    finite_tensors((v for state in optimizer.state.values() for v in state.values()), "Estado do AdamW")
    torch.set_rng_state(saved["torch_rng"])
    rng.set_state(saved["train_rng"])


def preflight(manifest, expected, counts, settings, output, artifacts, resume):
    require(output.is_dir() if resume else not output.exists(), "Diretório de checkpoints incompatível com a execução.")
    require(resume or not any((artifacts / name).exists() for name in
            ("preflight.json", "config.json", "metrics.csv", "evaluation-64.csv", "completion.json")),
            "Já existem resultados científicos neste destino.")
    subprocess.run(["git", "merge-base", "--is-ancestor", "44af614e054a6d0deecc81684b6598f82616fb93", "HEAD"],
                   check=True)
    historical = verify_hashes()
    for line in Path("experiments/002/phase-04/checkpoints-phase4.sha256").read_text().splitlines():
        expected_hash, path = line.split(maxsplit=1)
        require(digest(Path(path).read_bytes()) == expected_hash, f"SHA-256 histórico divergente: {path}")
        historical[path] = expected_hash
    require(len(historical) == 26, "Inventário histórico incompleto.")
    locked(PREPARATION, "manifests.sha256",
           ("corpus-5m.json", "corpus-7m.json", "corpus-10m.json", "validation.json", "holdout.json"))
    train_docs, val_docs, chars, fingerprint = load_manifest(manifest)
    require(fingerprint == expected, "Hashes do corpus divergentes.")
    actual = [len(train_docs), sum(map(len, train_docs)), len(val_docs), sum(map(len, val_docs))]
    require(actual == counts, "Volume ou número de documentos divergente.")
    vocab = Vocabulary(chars)
    model, optimizer, rng = initialize(chars, settings)
    baseline = load_checkpoint(BASELINE)
    require(baseline["step"] == 0 and baseline["vocabulary"] == chars and baseline["config"] == asdict(model.config),
            "Configuração histórica divergente.")
    require(all(torch.equal(tensor, baseline["model"][name]) for name, tensor in model.state_dict().items()),
            "Inicialização divergente do passo zero do Experimento 002.")
    require(torch.equal(torch.get_rng_state(), baseline["torch_rng"])
            and torch.equal(rng.get_state(), baseline["train_rng"]), "Estados aleatórios iniciais divergentes.")
    require(not optimizer.state and sum(p.numel() for p in model.parameters()) == 835685, "Modelo ou AdamW divergente.")
    require(optimizer.state_dict()["param_groups"] == baseline["optimizer"]["param_groups"],
            "Hiperparâmetros do AdamW divergentes.")
    require(asdict(model.config) == dict(vocab_size=101, context=128, width=128, layers=4, heads=4, dropout=.1)
            and all(b.linear1.out_features == 512 and b.self_attn.num_heads == 4 for b in model.blocks),
            "Arquitetura divergente.")
    parts = [Partition(docs, vocab, 128) for docs in (train_docs, val_docs)]
    for docs, part in zip((train_docs, val_docs), parts):
        offset = position = 0
        for doc in docs:
            count = len(doc) - 128
            require(part.starts[position].item() == offset
                    and part.starts[position+count-1].item() == offset+count-1, "Janela cruza um documento.")
            position += count
            offset += len(doc)
        require(position == part.size, "Total de janelas divergente.")
    free_disk = shutil.disk_usage(artifacts).free
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available_memory = int(memory["MemAvailable"].split()[0]) * 1024
    require(free_disk >= 512 * 1024**2 and available_memory >= 1024**3, "Recursos insuficientes.")
    commit = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    config = {**settings, "architecture": asdict(model.config), "vocabulary": chars, "fingerprint": fingerprint,
              "manifest": str(manifest), "counts": actual, "parameters": 835685, "feedforward": 512,
              "adamw": json.loads(json.dumps({k:v for k,v in optimizer.param_groups[0].items() if k != "params"})),
              "origin_commit": commit, "python": platform.python_version(), "pytorch": str(torch.__version__)}
    report = {"status": "approved", "historical_checkpoint_sha256": historical, "available_disk_bytes": free_disk,
              "available_memory_bytes": available_memory, "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
              "kernel": platform.release(), "git_branch": subprocess.check_output(
                  ["git","branch","--show-current"],text=True).strip(),
              "initial_weights_equal": True, "initial_rng_equal": True, "holdout_text_loaded": False,
              "window_counts": [p.size for p in parts], "vocabulary_and_manifests_verified": True}
    return model, optimizer, rng, parts, config, report


def row(step, losses):
    train_loss, val_loss = losses
    return {"step": step, "train_loss": train_loss, "validation_loss": val_loss,
            "train_perplexity": math.exp(train_loss), "validation_perplexity": math.exp(val_loss),
            "gap": val_loss - train_loss}


def materialize(output, artifacts, progress, config):
    step = progress["step"]
    latest = output / "latest.pt"
    if step == progress["best"]["step"]:
        link(latest, output / "best.pt")
    else:
        best = load_checkpoint(output / "best.pt")
        require(best["experiment"] == config and best["step"] == progress["best"]["step"]
                and best["evaluation"][-1]["validation_loss"] == progress["best"]["loss"],
                "Checkpoint best divergente.")
    if step % config["snapshot_interval"] == 0:
        link(latest, output / f"model-{step:05d}.pt")
    csv_file(artifacts / "metrics.csv", progress["metrics"])
    csv_file(artifacts / "evaluation-64.csv", progress["evaluation"])


def run(model, optimizer, rng, parts, config, output, artifacts, resume=False):
    started = perf_counter()
    step, metrics, evaluation, best, seconds, elapsed_before = 0, [], [], None, 0., 0.
    if resume:
        saved = load_checkpoint(output / "latest.pt")
        restore(saved, model, optimizer, rng, config)
        step, metrics, evaluation, best, seconds, elapsed_before = (
            saved[key] for key in ("step", "metrics", "evaluation", "best", "update_seconds", "elapsed_seconds")
        )
        materialize(output, artifacts, saved, config)
    last_valid = step if resume else None
    minibatch = None
    try:
        first = step + 1 if resume else 0
        for step in range(first, config["final_step"] + 1):
            if step:
                tick = perf_counter()
                minibatch = update(model, optimizer, parts[0], config["batch_size"], rng)
                seconds += perf_counter() - tick
            if step % config["eval4_interval"]:
                continue
            wide = step % config["eval64_interval"] == 0
            four, large = zip(*(evaluate_fixed(model, part, config["batch_size"], config[seed], 64 if wide else 4)
                                for part, seed in zip(parts, ("train_eval_seed", "validation_eval_seed"))))
            elapsed = elapsed_before + perf_counter() - started
            rate = step * config["batch_size"] * config["architecture"]["context"] / seconds if seconds else None
            metrics.append({**row(step, four), "minibatch_loss": minibatch,
                            "tokens_per_second": rate, "elapsed_seconds": elapsed})
            print(f"step={step} train4={four[0]:.6f} val4={four[1]:.6f} "
                  f"minibatch={minibatch} tokens/s={rate or 0:.0f} seconds={elapsed:.2f}", flush=True)
            if not wide:
                continue
            best = best_result(best, step, large[1])
            evaluation.append({**row(step, large), "best_step": best["step"], "best_validation_loss": best["loss"]})
            progress = dict(step=step, metrics=metrics, evaluation=evaluation, best=best,
                            update_seconds=seconds, elapsed_seconds=elapsed)
            finite_tensors((v for state in optimizer.state.values() for v in state.values()), "Estado do AdamW")
            state = capture(model, optimizer, rng, config, progress)
            save_atomic(output/"latest.pt", lambda temp: torch.save(state, temp))
            last_valid = step
            materialize(output, artifacts, progress, config)
            print(f"step={step} train64={large[0]:.6f} val64={large[1]:.6f} best={best['step']}", flush=True)
        require(last_valid == config["final_step"], "Último checkpoint não corresponde ao orçamento previsto.")
        link(output/"latest.pt", output/"final.pt")
        json_file(artifacts/"completion.json", {
            "reason": "budget_complete", "last_valid_step": last_valid, "best": best,
            "elapsed_seconds": elapsed_before + perf_counter() - started, "update_seconds": seconds,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
    except (Exception, KeyboardInterrupt) as error:
        json_file(artifacts/"completion.json", {
            "reason": type(error).__name__, "detail": str(error).replace(str(Path.cwd())+"/", ""),
            "last_valid_step": last_valid, "elapsed_seconds": elapsed_before + perf_counter() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--expected", type=Path, help="JSON com hashes e contagens esperados para outra fase")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--artifacts", type=Path, default=PHASE)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    expected, counts = EXPECTED, [366, 4515664, 223, 501280]
    if args.expected:
        specification = json.loads(args.expected.read_text(encoding="utf-8"))
        expected, counts = specification["fingerprint"], specification["counts"]
    elif args.manifest != MANIFEST:
        parser.error("O manifesto alternativo exige hashes e contagens explícitos.")
    if args.resume and (args.output/"final.pt").exists():
        parser.error("A execução já tem um checkpoint final.")
    try:
        model, optimizer, rng, parts, config, report = preflight(
            args.manifest, expected, counts, EXPERIMENT, args.output, args.artifacts, args.resume,
        )
    except Exception as error:
        target = args.artifacts/"preflight-failure.json"
        if args.artifacts.is_dir() and not target.exists():
            json_file(target, {"status": "failed", "reason": str(error).replace(str(Path.cwd())+"/", "")})
        raise
    if not args.resume:
        args.output.mkdir()
        json_file(args.artifacts/"preflight.json", report)
        json_file(args.artifacts/"config.json", config)
    else:
        require(json.loads((args.artifacts/"config.json").read_text()) == config,
                "Configuração registrada incompatível com a retomada.")
    print("Preflight aprovado. Pesos iniciais e RNGs idênticos ao passo zero do Experimento 002.", flush=True)
    run(model, optimizer, rng, parts, config, args.output, args.artifacts, args.resume)


if __name__ == "__main__":
    main()

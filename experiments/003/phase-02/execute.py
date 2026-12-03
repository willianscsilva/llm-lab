"""Run one verified Corpus Lab phase from a fresh, historical initialization."""

import argparse
import csv
import json
import math
import resource
import os
import platform
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from corpus import Partition
from corpus_manifest import digest, load_manifest, locked
from experiment_common import evaluate_fixed, verify_checkpoint_manifests
from generate import Vocabulary, load_checkpoint
from model import CausalTransformer, Config
from train import loss_on

PHASE = Path("experiments/003/phase-02")
OUTPUT = Path("checkpoints/experiment-003-phase2")
PREPARATION = PHASE.parent / "preparation"
PHASE1 = PHASE.parent / "phase-01"
BASELINE = Path("checkpoints/experiment-002-0000.pt")
BASELINE1 = Path("checkpoints/experiment-003-phase1/model-00000.pt")
MANIFEST = PREPARATION / "corpus-7m.json"
EXPECTED = {
    "train": "d712d3f569846ea2d2435614fa46018995b6bda12ce91ce86518c90aab89a371",
    "validation": "d262c6281e18a64ced4069aa6611117d76d970e44245b63157cf3aea44ac335b",
    "vocabulary": "69854c4f1a057629acbaa02e881579cdda4916332c3dbd505b593a897d6db694",
}
COUNTS = [416, 6526605, 223, 501280]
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


def row(step, losses):
    train_loss, val_loss = losses
    return {"step": step, "train_loss": train_loss, "validation_loss": val_loss,
            "train_perplexity": math.exp(train_loss), "validation_perplexity": math.exp(val_loss),
            "gap": val_loss - train_loss}


def state_path(output, step, config):
    prefix = "model" if step % config["snapshot_interval"] == 0 else "state"
    return output / f"{prefix}-{step:05d}.pt"


def read_state(path, config):
    expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    require(digest(path.read_bytes()) == expected, f"SHA-256 divergente: {path.name}")
    state = load_checkpoint(path)
    require(state["experiment"] == config and state["vocabulary"] == config["vocabulary"]
            and state["config"] == config["architecture"], "Configuração incompatível com checkpoint.")
    step = state["step"]
    require(0 <= step <= config["final_step"] and state_path(path.parent, step, config) == path,
            "Passo incompatível com o arquivo.")
    require([row["step"] for row in state["metrics"]] == list(range(0, step+1, config["eval4_interval"]))
            and [row["step"] for row in state["evaluation"]] == list(range(0, step+1, config["eval64_interval"]))
            and state["metrics"][-1]["step"] == state["evaluation"][-1]["step"] == step,
            "Histórico de métricas incompleto.")
    evaluation = state["evaluation"]
    require(all(math.isfinite(r["validation_loss"]) for r in evaluation), "Métrica não finita no checkpoint.")
    best = min(evaluation, key=lambda r: r["validation_loss"])
    require(state["best"] == {"step": best["step"], "loss": best["validation_loss"]},
            "Seleção do melhor checkpoint inconsistente.")
    return state


def repair_aliases(output, path, state, config):
    best = state_path(output, state["best"]["step"], config)
    link(best, output / "best.pt")
    link(path, output / "latest.pt")
    if state["step"] == config["final_step"]:
        link(path, output / "final.pt")
    elif (output/"final.pt").exists():
        (output/"final.pt").unlink()


def committed_paths(output):
    return sorted((p for p in output.glob("*.pt")
                   if p.name.startswith(("model-", "state-")) and p.with_suffix(".sha256").exists()),
                  key=lambda p: int(p.stem.rsplit("-", 1)[1]), reverse=True)


def recover(output, config):
    for path in committed_paths(output):
        try:
            state = read_state(path, config)
            best_path = state_path(output, state["best"]["step"], config)
            best = state if path == best_path else read_state(best_path, config)
            require(best["evaluation"][-1]["validation_loss"] == state["best"]["loss"]
                    and best["evaluation"] == state["evaluation"][:len(best["evaluation"])],
                    "Histórico do melhor checkpoint divergente.")
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, EOFError) as error:
            print(f"Checkpoint ignorado: {path.name}: {error}", flush=True)
            continue
        repair_aliases(output, path, state, config)
        return path, state
    raise ValueError("Nenhum estado integralmente válido para recuperar.")


def persist(output, state, config, previous):
    path = state_path(output, state["step"], config)
    checksum = path.with_suffix(".sha256")
    # Discard a stale commit marker before replacing any payload on replay.
    checksum.unlink(missing_ok=True)
    save_atomic(path, lambda temporary: torch.save(state, temporary))
    hashed = digest(path.read_bytes())
    save_atomic(checksum, lambda temporary: temporary.write_text(hashed+"\n", encoding="ascii"))
    repair_aliases(output, path, state, config)
    keep = {path, previous, state_path(output, state["best"]["step"], config)}
    if previous is not None:
        keep.add(state_path(output, state["evaluation"][-2]["best_step"], config))
    for candidate in output.glob("state-*.pt"):
        if candidate not in keep:
            candidate.with_suffix(".sha256").unlink(missing_ok=True)
            candidate.unlink(missing_ok=True)
    return path


def historical_hashes():
    return verify_checkpoint_manifests([
        Path("experiments/002/phase-03/checkpoints-before.sha256"),
        Path("experiments/002/phase-03/checkpoints-phase3.sha256"),
        Path("experiments/002/phase-04/checkpoints-phase4.sha256"),
        PHASE1/"checkpoints.sha256",
    ])


def validation_windows(partition):
    rng = torch.Generator().manual_seed(43)
    chunks = bytearray()
    for _ in range(64):
        x, y = partition.sample(128, 8, rng)
        chunks.extend(bytes(x.flatten().tolist()))
        chunks.extend(bytes(y.flatten().tolist()))
    return digest(chunks)


def preflight(manifest, expected, counts, settings, output, artifacts, resume):
    require(output.is_dir() if resume else not output.exists(), "Diretório de checkpoints incompatível.")
    require(resume or not any((artifacts / name).exists() for name in
            ("preflight.json", "config.json", "metrics.csv", "evaluation-64.csv", "completion.json")),
            "Já existem resultados científicos neste destino.")
    subprocess.run(["git","merge-base","--is-ancestor","1215b70c3b6a49cd8e2896919fb59af075823859","HEAD"],
                   check=True)
    historical = historical_hashes()
    require(len(historical) == 38, "Inventário histórico incompleto.")
    manifests, _ = locked(PREPARATION, "manifests.sha256",
                          ("corpus-5m.json","corpus-7m.json","corpus-10m.json","validation.json","holdout.json"))
    previous = {row["id"]: row for row in manifests["corpus-5m.json"]["documents"]}
    current = {row["id"]: row for row in manifests[manifest.name]["documents"]}
    require(previous.keys() < current.keys() and all(row == current[key] for key,row in previous.items()),
            "Documentos compartilhados divergentes.")
    train_docs, val_docs, chars, fingerprint = load_manifest(manifest)
    require(fingerprint == expected, "Hashes do corpus divergentes.")
    actual = [len(train_docs), sum(map(len, train_docs)), len(val_docs), sum(map(len, val_docs))]
    require(actual == counts, "Volume ou número de documentos divergente.")
    vocab = Vocabulary(chars)
    model, optimizer, rng = initialize(chars, settings)
    architecture = asdict(model.config)
    for path in (BASELINE, BASELINE1):
        baseline = load_checkpoint(path)
        require(baseline["step"] == 0 and baseline["vocabulary"] == chars and baseline["config"] == architecture,
                f"Configuração inicial histórica divergente: {path}.")
        require(all(torch.equal(t, baseline["model"][name]) for name,t in model.state_dict().items()),
                f"Inicialização divergente: {path}.")
        require(torch.equal(torch.get_rng_state(), baseline["torch_rng"])
                and torch.equal(rng.get_state(), baseline["train_rng"]), "Estados aleatórios iniciais divergentes.")
        require(not baseline["optimizer"]["state"] and
                optimizer.state_dict()["param_groups"] == baseline["optimizer"]["param_groups"],
                "Hiperparâmetros do AdamW divergentes.")
    require(not optimizer.state and sum(p.numel() for p in model.parameters()) == 835685, "Modelo ou AdamW divergente.")
    require(architecture == dict(vocab_size=101, context=128, width=128, layers=4, heads=4, dropout=.1)
            and all(b.linear1.out_features == 512 and b.self_attn.num_heads == 4 for b in model.blocks),
            "Arquitetura divergente.")
    parts = [Partition(docs, vocab, 128) for docs in (train_docs, val_docs)]
    for docs, part in zip((train_docs, val_docs), parts):
        offset = position = 0
        for doc in docs:
            count = len(doc) - 128
            expected_starts = torch.arange(offset, offset + count)
            require(torch.equal(part.starts[position:position+count], expected_starts), "Janela cruza um documento.")
            position += count
            offset += len(doc)
        require(position == part.size, "Total de janelas divergente.")
    _, phase1_val, phase1_chars, _ = load_manifest(PREPARATION/"corpus-5m.json")
    require(val_docs == phase1_val and chars == phase1_chars, "Validação da fase 1 divergente.")
    phase1_partition = Partition(phase1_val, vocab,128)
    hashed_windows = validation_windows(parts[1])
    require(hashed_windows == validation_windows(phase1_partition), "Janelas fixas divergentes.")
    reference = load_checkpoint(BASELINE1)["evaluation"][0]["validation_loss"]
    require(evaluate_fixed(model, parts[1], 8, 43, 64)[1] == reference,
            "Loss inicial da validação comum divergente.")
    disk = shutil.disk_usage(artifacts).free
    memory = dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0])*1024
    require(disk >= 512*1024**2 and available >= 1024**3, "Recursos insuficientes.")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    adamw = {k:v for k,v in optimizer.param_groups[0].items() if k != "params"}
    config = {**settings, "architecture": architecture, "vocabulary": chars, "fingerprint": fingerprint,
              "manifest": str(manifest), "counts": actual, "parameters": 835685, "feedforward": 512,
              "adamw": json.loads(json.dumps(adamw)), "origin_commit": commit,
              "python": platform.python_version(), "pytorch": str(torch.__version__)}
    old_config = json.loads((PHASE1/"config.json").read_text())
    require(all(config[key] == old_config[key] for key in (*EXPERIMENT, "architecture", "adamw")),
            "Configuração científica difere da fase 1.")
    report = {"status":"approved", "historical_checkpoint_sha256":historical,
              "available_disk_bytes":disk, "available_memory_bytes":available,
              "os":platform.freedesktop_os_release().get("PRETTY_NAME"), "kernel":platform.release(),
              "git_branch":subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
              "initial_weights_equal":True, "initial_rng_equal":True, "holdout_text_loaded":False,
              "window_counts":[p.size for p in parts], "vocabulary_and_manifests_verified":True,
              "phase1_training_documents_identical":len(previous), "common_windows_sha256":hashed_windows}
    return model, optimizer, rng, parts, config, report


def run(model, optimizer, rng, parts, config, output, artifacts, resume=False):
    started = perf_counter()
    step, metrics, evaluation, best, seconds, elapsed_before, previous = 0, [], [], None, 0., 0., None
    if resume:
        previous, saved = recover(output, config)
        restore(saved, model, optimizer, rng, config)
        step, metrics, evaluation, best, seconds, elapsed_before = (
            saved[key] for key in ("step","metrics","evaluation","best","update_seconds","elapsed_seconds")
        )
        csv_file(artifacts/"metrics.csv", metrics)
        csv_file(artifacts/"evaluation-64.csv", evaluation)
    last_valid = step if resume else None
    minibatch = None
    try:
        for step in range(step+1 if resume else 0, config["final_step"]+1):
            if step:
                tick = perf_counter()
                minibatch = update(model, optimizer, parts[0], config["batch_size"], rng)
                seconds += perf_counter()-tick
            if step % config["eval4_interval"]:
                continue
            wide = step % config["eval64_interval"] == 0
            four, large = zip(*(evaluate_fixed(model, part, config["batch_size"], config[seed], 64 if wide else 4)
                                for part,seed in zip(parts,("train_eval_seed","validation_eval_seed"))))
            elapsed = elapsed_before + perf_counter()-started
            rate = step * config["batch_size"] * config["architecture"]["context"] / seconds if seconds else None
            metrics.append({**row(step,four), "minibatch_loss":minibatch,
                            "tokens_per_second":rate, "elapsed_seconds":elapsed})
            print(f"step={step} train4={four[0]:.6f} val4={four[1]:.6f} "
                  f"minibatch={minibatch} tokens/s={rate or 0:.0f} seconds={elapsed:.2f}",flush=True)
            if not wide:
                continue
            best = best_result(best,step,large[1])
            evaluation.append({**row(step,large),"best_step":best["step"],"best_validation_loss":best["loss"]})
            progress = dict(step=step,metrics=metrics,evaluation=evaluation,best=best,
                            update_seconds=seconds,elapsed_seconds=elapsed)
            finite_tensors((v for state in optimizer.state.values() for v in state.values()),"Estado do AdamW")
            previous = persist(output,capture(model,optimizer,rng,config,progress),config,previous)
            last_valid = step
            csv_file(artifacts/"metrics.csv",metrics)
            csv_file(artifacts/"evaluation-64.csv",evaluation)
            print(f"step={step} train64={large[0]:.6f} val64={large[1]:.6f} best={best['step']}",flush=True)
        require(last_valid == config["final_step"], "Orçamento incompleto.")
        json_file(artifacts/"completion.json", {
            "reason":"budget_complete","last_valid_step":last_valid,"best":best,
            "elapsed_seconds":elapsed_before+perf_counter()-started,"update_seconds":seconds,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
    except (Exception, KeyboardInterrupt) as error:
        try:
            _, recovered = recover(output,config)
            last_valid = recovered["step"]
        except Exception:
            pass
        json_file(artifacts/"completion.json", {
            "reason":type(error).__name__,"detail":str(error).replace(str(Path.cwd())+"/",""),
            "last_valid_step":last_valid,"elapsed_seconds":elapsed_before+perf_counter()-started,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=MANIFEST)
    parser.add_argument("--expected",type=Path,help="JSON de hashes e contagens esperados para outra fase")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--artifacts",type=Path,default=PHASE)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    expected, counts = EXPECTED, COUNTS
    if args.expected:
        specification = json.loads(args.expected.read_text(encoding="utf-8"))
        expected, counts = specification["fingerprint"], specification["counts"]
    elif args.manifest != MANIFEST:
        parser.error("O manifesto alternativo exige hashes e contagens explícitos.")
    try:
        model, optimizer, rng, parts, config, report = preflight(
            args.manifest,expected,counts,EXPERIMENT,args.output,args.artifacts,args.resume,
        )
    except Exception as error:
        target = args.artifacts/"preflight-failure.json"
        if args.artifacts.is_dir() and not target.exists():
            json_file(target,{"status":"failed","reason":str(error).replace(str(Path.cwd())+"/","")})
        raise
    if not args.resume:
        args.output.mkdir()
        json_file(args.artifacts/"preflight.json",report)
        json_file(args.artifacts/"config.json",config)
    else:
        require(json.loads((args.artifacts/"config.json").read_text()) == config,
                "Configuração registrada incompatível com a retomada.")
    print("Preflight aprovado. Inicialização histórica, corpus e janelas comuns verificados.",flush=True)
    run(model,optimizer,rng,parts,config,args.output,args.artifacts,args.resume)


if __name__ == "__main__":
    main()

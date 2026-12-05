"""Run Experiment 003 phase 3 with the historical training protocol."""

import argparse
import fcntl
import importlib.util
import json
import os
import platform
import re
import resource
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, time

import torch

from corpus import Partition
from corpus_manifest import digest, load_manifest, locked
from experiment_common import evaluate_fixed, verify_checkpoint_manifests
from generate import Vocabulary, load_checkpoint


PHASE = Path("experiments/003/phase-03")
PHASE1 = PHASE.with_name("phase-01")
PHASE2 = PHASE.with_name("phase-02")
PREPARATION = PHASE.with_name("preparation")
OUTPUT = Path("checkpoints/experiment-003-phase3")
MANIFEST = PREPARATION / "corpus-10m.json"
EXPECTED = {
    "train": "e6dc4ed04855a6ce7238199bbaaf7b62ce84fbc4053c6d7671981c38486b2702",
    "validation": "d262c6281e18a64ced4069aa6611117d76d970e44245b63157cf3aea44ac335b",
    "vocabulary": "69854c4f1a057629acbaa02e881579cdda4916332c3dbd505b593a897d6db694",
}
COUNTS = [455, 9564501, 223, 501280]
MERGE = "6d252983bfd1e95eaaf6a1cba0542d380b3bf589"


def historical_module(script):
    path = PHASE2 / script
    spec = importlib.util.spec_from_file_location("phase2_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protocol = historical_module("execute.py")
(EXPERIMENT, initialize, update, capture, restore, require, row, best_result, json_file, csv_file,
 finite_tensors, state_path, validation_windows) = (
    protocol.EXPERIMENT, protocol.initialize, protocol.update, protocol.capture, protocol.restore,
    protocol.require, protocol.row, protocol.best_result, protocol.json_file, protocol.csv_file,
    protocol.finite_tensors, protocol.state_path, protocol.validation_windows,
)


def historical_hashes():
    return {**protocol.historical_hashes(),
            **verify_checkpoint_manifests([PHASE2 / "checkpoints.sha256"])}


def implementation_hashes():
    paths = [PHASE / "execute.py", PHASE2 / "execute.py", Path("corpus.py"), Path("corpus_manifest.py"),
             Path("model.py"), Path("train.py"), Path("generate.py"), Path("experiment_common.py")]
    return {str(path): digest(path.read_bytes()) for path in paths}


def preflight(resume):
    if not resume:
        allowed = {"execute.py", "analysis.py", "test_phase3.py", "README.md", "tests.txt",
                   "training.log", "training-time.txt", "preflight-attempts.jsonl", "__pycache__"}
        require(all(p.name in allowed for p in PHASE.iterdir()), "Já existem resultados científicos neste destino.")
    subprocess.run(["git", "merge-base", "--is-ancestor", MERGE, "HEAD"], check=True)
    model, optimizer, rng, parts, config, report = protocol.preflight(
        MANIFEST, EXPECTED, COUNTS, EXPERIMENT, OUTPUT, PHASE, resume
    )
    historical = historical_hashes()
    require(len(historical) == 50, "Inventário histórico incompleto.")
    manifests, hashes = locked(PREPARATION, "manifests.sha256",
                               ("corpus-5m.json", "corpus-7m.json", "corpus-10m.json",
                                "validation.json", "holdout.json"))
    cumulative = {}
    for name, count in (("corpus-5m.json", 366), ("corpus-7m.json", 416)):
        current = {row["id"]: row for row in manifests[MANIFEST.name]["documents"]}
        previous = manifests[name]["documents"]
        require(len(previous) == count and all(current.get(r["id"]) == r for r in previous),
                f"Identidade dos documentos compartilhados divergente: {name}.")
        cumulative[name] = count
    require(sum(COUNTS[1::2]) == 10065781, "Volume total divergente.")
    baseline2 = load_checkpoint(Path("checkpoints/experiment-003-phase2/model-00000.pt"))
    require(baseline2["step"] == 0 and baseline2["vocabulary"] == config["vocabulary"]
            and baseline2["config"] == config["architecture"], "Configuração inicial da fase 2 divergente.")
    require(all(torch.equal(tensor, baseline2["model"][name]) for name, tensor in model.state_dict().items()),
            "Pesos iniciais da fase 2 divergentes.")
    require(torch.equal(baseline2["torch_rng"], torch.get_rng_state())
            and torch.equal(baseline2["train_rng"], rng.get_state()), "RNG inicial da fase 2 divergente.")
    require(baseline2["optimizer"] == optimizer.state_dict(), "AdamW inicial da fase 2 divergente.")
    _, val2, chars2, _ = load_manifest(PREPARATION / "corpus-7m.json")
    windows2 = validation_windows(Partition(val2, Vocabulary(chars2), 128))
    previous_report = json.loads((PHASE2 / "preflight.json").read_text(encoding="utf-8"))
    require(windows2 == previous_report["common_windows_sha256"] == report["common_windows_sha256"],
            "Janelas anteriores da validação comum divergentes.")
    previous_config = json.loads((PHASE2 / "config.json").read_text(encoding="utf-8"))
    require(all(config[key] == previous_config[key] for key in (*EXPERIMENT, "architecture", "adamw")),
            "Configuração científica difere da fase 2.")
    require(shutil.disk_usage(OUTPUT.parent).free >= 1024**3, "Espaço para checkpoints insuficiente.")
    origin = config.pop("origin_commit")
    config["implementation_sha256"] = implementation_hashes()
    report.update(historical_checkpoint_sha256=historical, origin_commit=origin, phase2_merge_commit=MERGE,
                  manifest_sha256=hashes, vocabulary_sha256=EXPECTED["vocabulary"], cumulative_documents=cumulative,
                  total_characters=sum(COUNTS[1::2]), holdout_isolation_by_id_and_sha256=True,
                  python=config["python"], pytorch=config["pytorch"], dependencies={
                      name: version(name) for name in ("torch", "typing_extensions", "sympy", "filelock")}, architecture=config["architecture"],
                  adamw=config["adamw"], target_characters=20000 * 8 * 128,
                  platform=platform.machine(), tests_sha256=digest((PHASE / "tests.txt").read_bytes()))
    return model, optimizer, rng, parts, config, report


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_write(path, write):
    def flushed(temp):
        write(temp)
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
    protocol.save_atomic(path, flushed)
    fsync_directory(path.parent)


def link(source, destination):
    if destination.exists() and source.samefile(destination):
        return
    protocol.link(source, destination)
    fsync_directory(destination.parent)


def read_hashed(path, expected):
    require(re.fullmatch(r"[0-9a-f]{64}", expected), f"SHA-256 inválido: {path.name}.")
    require(digest(path.read_bytes()) == expected, f"SHA-256 divergente: {path.name}.")
    return load_checkpoint(path)


def read_state(path, config, aliases):
    expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip()
    source = path
    try:
        state = read_hashed(path, expected)
    except (FileNotFoundError, ValueError) as error:
        for alias in aliases:
            try:
                state = read_hashed(alias, expected)
            except (FileNotFoundError, ValueError):
                continue
            source = alias
            break
        else:
            raise ValueError(f"{path.name} sem cópia autenticada: {error}") from error
    require(state["experiment"] == config and state["vocabulary"] == config["vocabulary"]
            and state["config"] == config["architecture"], "Configuração ou implementação incompatível.")
    step = state["step"]
    require(0 <= step <= config["final_step"] and path == state_path(path.parent, step, config),
            "Passo incompatível com o arquivo.")
    best = None
    for name, interval in (("metrics", "eval4_interval"), ("evaluation", "eval64_interval")):
        require([r["step"] for r in state[name]] == list(range(0, step+1, config[interval])),
                "Histórico de métricas incompleto.")
        for measured in state[name]:
            require(all(value is None or isinstance(value, (int, float)) and float("-inf") < value < float("inf")
                        for value in measured.values()), "Métrica não finita ou inválida.")
    for measured in state["evaluation"]:
        best = best_result(best, measured["step"], measured["validation_loss"])
        require(best == {"step": measured["best_step"], "loss": measured["best_validation_loss"]},
                "Histórico de seleção do melhor checkpoint inconsistente.")
    require(state["best"] == best, "Melhor checkpoint inconsistente com o histórico.")
    finite_tensors(state["model"].values(), "Parâmetros do checkpoint")
    finite_tensors((v for group in state["optimizer"]["state"].values() for v in group.values()), "AdamW do checkpoint")
    return source, state


def publish(output, path, best, step, config):
    link(best, output / "best.pt")
    link(path, output / "latest.pt")
    if step == config["final_step"]:
        link(path, output / "final.pt")


def recover(output, config, validate=None):
    def locate(path, label):
        try:
            return read_state(path, config, [output / name for name in ("best.pt", "latest.pt", "final.pt")])
        except Exception as error:
            raise ValueError(f"{label} ({path.name}): {error}") from error

    markers = [p for p in output.glob("*.sha256") if re.fullmatch(r"(model|state)-\d{5}", p.stem)]
    require(markers, "Nenhum estado publicado com SHA-256.")
    newest = max(markers, key=lambda p: int(p.stem.split("-")[1])).with_suffix(".pt")
    source, state = locate(newest, "Estado de treinamento mais recente inválido")
    best_path = state_path(output, state["best"]["step"], config)
    best_source, best = (source, state) if newest == best_path else locate(
        best_path, f"Estado de treino no passo {state['step']} íntegro, melhor checkpoint indisponível"
    )
    require(all(best[name] == state[name][:len(best[name])] for name in ("metrics", "evaluation"))
            and best["evaluation"][-1]["validation_loss"] == state["best"]["loss"],
            "Estado recente íntegro, histórico do melhor checkpoint divergente.")
    if validate is not None:
        validate(state)
    for candidate, canonical in ((source, newest), (best_source, best_path)):
        if candidate != canonical:
            if canonical.exists():
                evidence = canonical.with_suffix(".corrupt-" + digest(canonical.read_bytes()))
                link(canonical, evidence)
            link(candidate, canonical)
    publish(output, newest, best_path, state["step"], config)
    return newest, state


def persist(output, state, config):
    path = state_path(output, state["step"], config)
    checksum = path.with_suffix(".sha256")
    require(not checksum.exists(), f"Já existe um estado publicado para o passo {state['step']}.")
    durable_write(path, lambda temporary: torch.save(state, temporary))
    hashed = digest(path.read_bytes())
    durable_write(checksum, lambda temporary: temporary.write_text(hashed+"\n", encoding="ascii"))
    best = state_path(output, state["best"]["step"], config)
    publish(output, path, best, state["step"], config)
    return path


def event(artifacts, kind, **fields):
    with (artifacts / "run-events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": kind, "unix_seconds": time(), **fields}, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run(model, optimizer, rng, parts, config, output, artifacts, resume=False):
    started = perf_counter()
    step, metrics, evaluation, best, seconds, elapsed_before = 0, [], [], None, 0., 0.
    if resume:
        _, saved = recover(output, config, lambda saved: restore(saved, model, optimizer, rng, config))
        event(artifacts, "resume", step=saved["step"],
              head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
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
                finite_tensors((v for slot in optimizer.state.values() for v in slot.values()), "Estado do AdamW")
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
            persist(output, capture(model, optimizer, rng, config, progress), config)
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
        except Exception as recovery_error:
            event(artifacts, "recovery_blocked", detail=str(recovery_error))
        event(artifacts, "interruption", step=step, last_valid_step=last_valid,
              detail=str(error).replace(str(Path.cwd())+"/",""))
        json_file(artifacts/"completion.json", {
            "reason":type(error).__name__,"detail":str(error).replace(str(Path.cwd())+"/",""),
            "last_valid_step":last_valid,"elapsed_seconds":elapsed_before+perf_counter()-started,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    fd = os.open(PHASE, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)
    finally:
        os.close(fd)


def launch(args):
    try:
        model, optimizer, rng, parts, config, report = preflight(args.resume)
        if args.resume:
            recorded = json.loads((PHASE / "config.json").read_text(encoding="utf-8"))
            require(recorded["science"] == config, "Configuração científica ou código incompatível com a retomada.")
            original = json.loads((PHASE / "preflight.json").read_text(encoding="utf-8"))
            require(original["historical_checkpoint_sha256"] == report["historical_checkpoint_sha256"],
                    "Histórico de checkpoints divergente.")
    except Exception as error:
        event(PHASE, "preflight_failed", detail=str(error).replace(str(Path.cwd())+"/",""))
        raise
    print("Preflight aprovado. Pesos, estados aleatórios, janelas e dados históricos verificados.", flush=True)
    if args.preflight_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if not args.resume:
        OUTPUT.mkdir()
        json_file(PHASE / "preflight.json", report)
        json_file(PHASE / "config.json", {"science": config, "origin_commit": report["origin_commit"]})
        event(PHASE, "start", step=0, head=report["origin_commit"])
    try:
        run(model, optimizer, rng, parts, config, OUTPUT, PHASE, args.resume)
    except Exception as error:
        event(PHASE, "execution_failed", detail=str(error).replace(str(Path.cwd())+"/",""))
        raise


if __name__ == "__main__":
    main()

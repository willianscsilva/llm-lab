"""Load verified Corpus Lab train/validation inputs without materializing copies."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path


CORPORA = ("corpus-5m.json", "corpus-7m.json", "corpus-10m.json")
MANIFESTS = (*CORPORA, "validation.json", "holdout.json")


def digest(raw):
    return sha256(raw).hexdigest()


def locked(root, lock, names):
    expected = {}
    for line in (root / lock).read_text(encoding="utf-8").splitlines():
        hashed, name = line.split(maxsplit=1)
        name = Path(name).name
        if name in expected or not re.fullmatch(r"[0-9a-f]{64}", hashed):
            raise ValueError(f"Entrada inválida em {lock}: {name}")
        expected[name] = hashed
    if set(expected) != set(names):
        raise ValueError(f"Arquivos incompatíveis em {lock}.")
    data = {}
    for name in names:
        raw = (root / name).read_bytes()
        if digest(raw) != expected[name]:
            raise ValueError(f"SHA-256 divergente: {name}")
        data[name] = json.loads(raw)
    return data, expected


def records(manifest, name):
    rows, ids, hashes = manifest["documents"], set(), set()
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Manifesto vazio: {name}")
    for row in rows:
        key, hashed, size = row["id"], row["sha256"], row["characters"]
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]*", key) or not re.fullmatch(r"[0-9a-f]{64}", hashed)
                or type(size) is not int or size <= 0 or key in ids or hashed in hashes):
            raise ValueError(f"Documento inválido ou duplicado em {name}: {key}")
        ids.add(key)
        hashes.add(hashed)
    if sum(row["characters"] for row in rows) != manifest["characters"]:
        raise ValueError(f"Total de caracteres divergente: {name}")
    return rows, ids, hashes


def load_manifest(path, context=128):
    root, name = path.parent, path.name
    if name not in CORPORA:
        raise ValueError("Selecione um manifesto de treino do Experimento 003.")
    manifests, hashes = locked(root, "manifests.sha256", MANIFESTS)
    entries = {key: records(value, key) for key, value in manifests.items()}
    train_sets = [entries[key][1] for key in CORPORA]
    if not train_sets[0] < train_sets[1] < train_sets[2]:
        raise ValueError("Os manifestos de treino não são estritamente cumulativos.")
    largest = {row["id"]: row for row in entries[CORPORA[-1]][0]}
    for key in CORPORA:
        if any(row != largest[row["id"]] for row in entries[key][0]):
            raise ValueError(f"Identidade divergente entre fases: {key}")
        if manifests[key]["validation_sha256"] != hashes["validation.json"]:
            raise ValueError(f"Validação comum divergente: {key}")
    for first, second in ((CORPORA[-1], "validation.json"), (CORPORA[-1], "holdout.json"),
                          ("validation.json", "holdout.json")):
        if any(entries[first][i] & entries[second][i] for i in (1, 2)):
            raise ValueError(f"Sobreposição entre {first} e {second}.")

    vocab, vocab_hash = locked(root, "vocabulary.sha256", ("vocabulary.json",))
    chars = vocab["vocabulary.json"]["entries"]
    if (not isinstance(chars, list) or len(chars) != 101 or chars[0] != "�"
            or any(not isinstance(c, str) or len(c) != 1 for c in chars) or len(set(chars)) != len(chars)):
        raise ValueError("Vocabulário fixo inválido.")
    if json.loads((root/"config.json").read_text(encoding="utf-8"))["vocabulary_sha256"] != vocab_hash["vocabulary.json"]:
        raise ValueError("Vocabulário fixo incompatível com a configuração do Experimento 003.")

    def load_texts(key):
        result = []
        for row in entries[key][0]:
            raw = (root / "local" / "documents" / (row["id"] + ".txt")).read_bytes()
            content = raw.decode("utf-8")
            if digest(raw) != row["sha256"] or len(content) != row["characters"] or len(content) <= context:
                raise ValueError(f"Integridade ou contexto inválido: {row['id']}")
            result.append(content)
        return result

    fingerprint = {"train": hashes[name], "validation": hashes["validation.json"],
                   "vocabulary": vocab_hash["vocabulary.json"]}
    return load_texts(name), load_texts("validation.json"), chars, fingerprint


def main():
    parser = argparse.ArgumentParser(description="Valida os insumos locais do Corpus Lab.")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        train, validation, chars, fingerprint = load_manifest(args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({"train_documents": len(train), "validation_documents": len(validation),
                      "vocabulary_size": len(chars), "fingerprint": fingerprint}, ensure_ascii=False))


if __name__ == "__main__":
    main()

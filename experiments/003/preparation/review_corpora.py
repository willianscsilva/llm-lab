"""Audit the existing local documents and simulate classification changes in memory."""

import json
import unicodedata
from collections import Counter
from pathlib import Path

from corpus_manifest import CORPORA, load_manifest


ROOT = Path(__file__).resolve().parent
COMMON = set("abcdefghijklmnopqrstuvxzáàâãéêíóôõúüç")
TECHNICAL = set("%=+−∕/°ºª{}^\\|")
TRACKED = "à—\u00a0%W"
PROPOSALS = {
    "wp-d979558d7104fe9b1949": "Verbete conceitual sobre posições epistemológicas.",
    "wp-94de30a6f54990a2e437": "Verbete sobre um objeto e sua prática, incluindo origem histórica.",
    "wp-fb2207effa8a9f3f881b": "Verbete sobre um fenômeno, sua prática e interpretações.",
    "wp-239bcd2654309e893437": "Verbete que define e descreve leis orbitais, com fórmulas e histórico.",
    "wp-5c28a681581ef7fd1c6c": "Verbete conceitual sobre uma escala de organização da pesquisa.",
    "wp-cee8d58fc890dd026cfa": "Verbete que define um campo de estudo, seus métodos e fronteiras.",
}


def category(char):
    kind = unicodedata.category(char)
    name = unicodedata.name(char, "")
    if char.casefold() in COMMON:
        return "letras_comuns_pt"
    if char in TECHNICAL or kind[0] in "SN" or (kind.startswith("L") and "LATIN" not in name):
        return "alfabetos_nao_latinos_ou_simbolos_tecnicos"
    if kind.startswith("P"):
        return "pontuacao"
    if char.isspace():
        return "espacos"
    return "outros"


def frequencies(counter, size):
    total = counter.total()
    groups = Counter()
    for char, count in counter.items():
        groups[category(char)] += count
    return {
        "characters": size, "unknown": total, "unknown_fraction": total / size,
        "categories": {key: {"count": count, "fraction_of_unknown": count / total} for key, count in sorted(groups.items())},
        "characters_by_frequency": [
            {"character": char, "codepoint": f"U+{ord(char):04X}", "count": count}
            for char, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        ],
        "tracked": {char: {"count": counter[char], "fraction_of_unknown": counter[char] / max(1,total),
                           "fraction_of_corpus": counter[char] / size} for char in TRACKED},
    }


def audit():
    metadata = {doc["id"]: doc for doc in map(json.loads, (ROOT/"documents.jsonl").read_text().splitlines())}
    validation = json.loads((ROOT/"validation.json").read_text())["documents"]
    results = {}
    for name in CORPORA:
        training = json.loads((ROOT/name).read_text())["documents"]
        train_text, val_text, chars, fingerprint = load_manifest(ROOT/name)
        known = set(chars[1:])
        distribution, proposal = Counter(), Counter()
        counts, split_report, contributors, changes = Counter(), {}, [], []
        size = 0
        for split, entries, texts in (("train",training,train_text), ("validation",validation,val_text)):
            unknown, split_size = Counter(), 0
            for entry, text in zip(entries, texts, strict=True):
                doc = metadata[entry["id"]]
                missed = Counter(char for char in text if char not in known)
                unknown.update(missed)
                split_size += len(text)
                distribution[doc["category"]] += len(text)
                corrected = "enciclopédico" if doc["id"] in PROPOSALS else doc["category"]
                proposal[corrected] += len(text)
                if corrected != doc["category"]:
                    changes.append({"id": doc["id"], "title": doc["title"], "split": split, "characters": len(text),
                                    "from": doc["category"], "to": corrected, "reason": PROPOSALS[doc["id"]]})
                if missed:
                    contributors.append({"id": doc["id"], "title": doc["title"], "split": split,
                                         "unknown": missed.total(), "rate": missed.total() / len(text),
                                         "tracked": {c: missed[c] for c in TRACKED}})
            split_report[split] = frequencies(unknown, split_size)
            counts.update(unknown)
            size += split_size
        results[name] = dict(fingerprint=fingerprint, combined=frequencies(counts,size), splits=split_report,
                             largest_contributors=sorted(contributors,key=lambda row: (-row["unknown"],row["id"]))[:10],
                             tracked_largest_contributors={
                                 char: sorted((row for row in contributors if row["tracked"][char]),
                                              key=lambda row: (-row["tracked"][char],row["id"]))[:3] for char in TRACKED
                             },
                             thematic_current=distribution,thematic_simulation=proposal,proposed_changes=changes)
    return results


if __name__ == "__main__":
    print(json.dumps(audit(),ensure_ascii=False,indent=2))

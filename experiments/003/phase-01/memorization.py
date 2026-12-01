"""Exact matching across documents, indexed by candidate sample substrings."""

from collections import defaultdict


def verbatim_batch(samples, documents, anchor=8):
    postings = defaultdict(list)
    for index, sample in enumerate(samples):
        for start in range(len(sample) - anchor + 1):
            postings[sample[start:start + anchor]].append((index, start))
    best = [(0, 0, "", 0) for _ in samples]
    coverage = [set() for _ in samples]
    for name, text in documents.items():
        document_best = [(0, 0, 0) for _ in samples]
        for offset in range(len(text) - anchor + 1):
            for sample_index, start in postings.get(text[offset:offset + anchor], ()):
                sample = samples[sample_index]
                if start and offset and sample[start-1] == text[offset-1]:
                    continue
                size = anchor
                while (start + size < len(sample) and offset + size < len(text)
                       and sample[start + size] == text[offset + size]):
                    size += 1
                document_best[sample_index] = max(document_best[sample_index], (size, -start, -offset))
                if size >= 32:
                    coverage[sample_index].update(range(start, start + size))
        for index, (size, start, offset) in enumerate(document_best):
            if size > best[index][0]:
                best[index] = size, -start, name, -offset
    results = []
    for sample, (size, start, name, _), covered in zip(samples, best, coverage):
        if not size:
            # Handles matches shorter than the anchor without indexing common individual letters.
            for name_candidate, text in documents.items():
                for length in range(min(len(sample), anchor - 1), size, -1):
                    position = next((i for i in range(len(sample)-length+1)
                                     if sample[i:i+length] in text), None)
                    if position is not None:
                        size, start, name = length, position, name_candidate
                        break
            if not name:
                name = next(iter(documents))
        results.append({"longest_chars": size, "document": name, "longest_text": sample[start:start+size],
                        "covered_fraction_32": len(covered) / len(sample)})
    return results

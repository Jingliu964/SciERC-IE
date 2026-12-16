"""Run four SciERC conditions on one randomly selected sentence per abstract."""

import argparse
import csv
import hashlib
import itertools
import json
import random
from pathlib import Path

from extract import run
from scierc import sentences, unpack
from scoring import MODES, rescore, score_output


def sample_file(data, count, seed, excluded, folder=Path("data")):
    with data.open() as source:
        documents = {}
        for line in source:
            if line.strip():
                document = json.loads(line)
                if document["doc_key"] not in excluded and document["sentences"]:
                    documents[document["doc_key"]] = document
    if count > len(documents):
        raise ValueError(f"Only {len(documents)} eligible abstracts in {data}")

    rng = random.Random(seed)
    chosen = rng.sample(sorted(documents), count)
    records, manifest = [], []
    for key in chosen:
        document = documents[key]
        index = rng.randrange(len(document["sentences"]))
        _, _, tokens, (entities, relations) = next(
            row for row in unpack(document) if row[1] == index
        )
        records.append({
            "doc_key": key, "sentences": [tokens],
            "ner": [sorted(entities)], "relations": [sorted(relations)],
        })
        manifest.append({"doc_key": key, "sentence_index": index})

    content = "".join(json.dumps(record) + "\n" for record in records)
    digest = hashlib.sha256(content.encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"comparison-{count}-{digest}.jsonl"
    target.write_text(content, encoding="utf-8")
    target.with_suffix(".manifest.json").write_text(json.dumps({
        "seed": seed,
        "source_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "excluded_abstracts": sorted(excluded),
        "sample": manifest,
        "gold_entities": sum(len(record["ner"][0]) for record in records),
        "gold_relations": sum(len(record["relations"][0]) for record in records),
    }, indent=2))
    return target


def counts(predicted, gold):
    return len(predicted & gold), len(predicted), len(gold)


def micro_f1(rows, indices):
    hits = predictions = gold = 0
    for i in indices:
        true_count, prediction_count, gold_count = rows[i]
        hits += true_count
        predictions += prediction_count
        gold += gold_count
    return 2 * hits / (predictions + gold) if predictions + gold else 0.0


def read_scores(folder, data):
    config = json.loads((folder / "config.json").read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest() != config["data"]:
        raise ValueError("The sample does not match the saved run.")
    samples = list(itertools.islice(sentences(data), config["sentences"]))
    if len(samples) != config["sentences"] or not samples:
        raise ValueError("The sample count does not match the saved run.")
    if len({sample[0] for sample in samples}) != len(samples):
        raise ValueError("Use the sample from run_comparison.py with one sentence per abstract.")

    results = {}
    for mode in MODES:
        entity_rows, relation_rows = [], []
        valid_rows = 0
        for i, (doc, sentence, tokens, gold) in enumerate(samples):
            record = json.loads((folder / f"{i}-{mode}.json").read_text())
            if (record["doc"], record["sentence"], record["mode"]) != (doc, sentence, mode):
                raise ValueError(f"Unexpected sample in {i}-{mode}.json")
            stage, (entities, relations), _ = score_output(record["raw"], len(tokens))
            valid_rows += stage == 3
            entity_rows.append(counts(entities, gold[0]))
            relation_rows.append(counts(relations, gold[1]))
        results[mode] = (entity_rows, relation_rows, valid_rows / len(samples))
    return results, len(samples)


def paired_intervals(results, count, draws, seed):
    pairs = list(itertools.combinations(MODES, 2))
    differences = {pair: [] for pair in pairs}
    rng = random.Random(seed)
    for _ in range(draws):
        indices = [rng.randrange(count) for _ in range(count)]
        scores = {mode: micro_f1(results[mode][1], indices) for mode in MODES}
        for a, b in pairs:
            differences[a, b].append(scores[a] - scores[b])

    # Bonferroni adjustment for all six pairwise comparisons.
    tail = 0.05 / (2 * len(pairs))
    low = int(tail * (draws - 1))
    high = int((1 - tail) * (draws - 1))
    intervals = {}
    for pair, values in differences.items():
        values.sort()
        intervals[pair] = (values[low], values[high])
    return intervals


def compare(folder, data, draws, seed):
    results, count = read_scores(folder, data)
    relation_scores = {
        mode: micro_f1(results[mode][1], range(count)) for mode in MODES
    }
    out = folder / "comparison.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "entity_f1", "relation_f1", "valid_output_rate"])
        for mode, relation_score in sorted(relation_scores.items(), key=lambda row: -row[1]):
            entities, _, validity = results[mode]
            writer.writerow([mode, micro_f1(entities, range(count)), relation_score, validity])

    intervals = paired_intervals(results, count, draws, seed)
    out_intervals = folder / "relation-f1-differences.csv"
    with out_intervals.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["first", "second", "f1_difference", "lower", "upper"])
        for (a, b), (low, high) in intervals.items():
            writer.writerow([a, b, relation_scores[a] - relation_scores[b], low, high])

    best_score = max(relation_scores.values())
    leaders = [mode for mode, score in relation_scores.items() if score == best_score]
    print(f"Highest observed relation F1: {', '.join(leaders)} ({best_score:.3f})")
    if len(leaders) != 1:
        print("Tie on the primary metric.")
    else:
        leader = leaders[0]
        ahead = True
        for a, b in intervals:
            low, high = intervals[a, b]
            if (a == leader and low <= 0) or (b == leader and high >= 0):
                ahead = False
        if ahead:
            print("Approximate adjusted bootstrap intervals favor this condition on every comparison.")
        else:
            print("The intervals do not establish a clear winner.")
    print(out)
    print(out_intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/test.json"))
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--pause", type=float, default=2)
    parser.add_argument("--draws", type=int, default=10000, help="Paired bootstrap draws")
    parser.add_argument("--compare-only", nargs=2, type=Path, metavar=("RUN", "SAMPLE"),
                        help="Compare saved responses without sampling or calling Ollama")
    args = parser.parse_args()
    if args.draws < 1000:
        parser.error("--draws must be at least 1000")
    if args.compare_only:
        compare(*args.compare_only, draws=args.draws, seed=args.seed)
        return
    if args.count < 1 or args.pause < 0:
        parser.error("--count must be positive and --pause cannot be negative")
    if not args.file.is_file():
        parser.error(f"Cannot find {args.file}. Run from the SciERC-IE project directory.")

    # This abstract supplied the three sentences already used for error analysis.
    sample = sample_file(args.file, args.count, args.seed, {"X96-1059"})
    print(f"Sample manifest: {sample.with_suffix('.manifest.json')}", flush=True)
    folder = run(sample, args.count, args.model, args.pause)
    print(f"Strict scores: {folder / 'scores.csv'}")
    print(f"Scores retaining valid items: {rescore(folder, sample)}")
    compare(folder, sample, draws=args.draws, seed=args.seed)


if __name__ == "__main__":
    main()

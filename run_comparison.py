"""Run four SciERC conditions on one randomly selected sentence per abstract."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from extract import run
from compare_scores import compare
from rescore import rescore
from scierc import unpack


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/test.json"))
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--pause", type=float, default=2)
    args = parser.parse_args()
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
    compare(folder, sample, draws=10000, seed=args.seed)


if __name__ == "__main__":
    main()

"""Re-score saved SciERC responses without calling Ollama."""

import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
from statistics import mean

from extract import MODES
from scierc import sentences
from scoring import annotations, decode, micro_scores, reject_constant


def score_output(raw, token_count):
    stage, parsed = decode(raw, token_count)
    if stage != 2:
        return stage, annotations(parsed), 0

    # A schema-valid response can still name invalid spans or relation endpoints.
    # Keep original entity indices until all relation references are resolved.
    output = json.loads(raw, parse_constant=reject_constant)
    entities = []
    remapped = {}
    for index, entity in enumerate(output["entities"]):
        start, end = int(entity["start"]), int(entity["end"])
        if start <= end < token_count:
            remapped[index] = len(entities)
            entities.append(dict(entity, start=start, end=end))

    relations = []
    for link in output["relations"]:
        head, tail = int(link["head"]), int(link["tail"])
        if head in remapped and tail in remapped:
            relations.append(dict(link, head=remapped[head], tail=remapped[tail]))

    invalid = len(output["relations"]) - len(relations)
    return stage, annotations(dict(entities=entities, relations=relations)), invalid


def rescore(run, data):
    config = json.loads((run / "config.json").read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest() != config["data"]:
        raise ValueError(f"{data} does not match the dataset saved in config.json")

    count = config["sentences"]
    samples = list(islice(sentences(data), count))
    if len(samples) != count:
        raise ValueError("The dataset has fewer sentences than recorded in config.json")

    # Read every response before writing the summary so incomplete runs fail cleanly.
    summaries = []
    for mode in MODES:
        stages, entity_pairs, relation_pairs = [], [], []
        bad_links = 0
        for index, (doc, sentence, tokens, gold) in enumerate(samples):
            path = run / f"{index}-{mode}.json"
            record = json.loads(path.read_text())
            if (record["doc"], record["sentence"], record["mode"]) != (doc, sentence, mode):
                raise ValueError(f"Unexpected document, sentence or mode in {path}")
            stage, (entities, relations), dropped = score_output(record["raw"], len(tokens))
            stages.append(stage)
            bad_links += dropped
            entity_pairs.append((entities, gold[0]))
            relation_pairs.append((relations, gold[1]))

        rates = [mean(stage >= level for stage in stages) for level in (1, 2, 3)]
        summaries.append([
            mode, count, *rates, bad_links, *micro_scores(entity_pairs), *micro_scores(relation_pairs)
        ])

    target = run / "scores-partial-validation.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "mode", "sentences", "json_valid", "schema_valid", "indices_valid",
            "discarded_invalid_links", "entity_p", "entity_r", "entity_f1",
            "relation_p", "relation_r", "relation_f1",
        ])
        for row in summaries:
            writer.writerow(row)
            print(f"{row[0]:12} entity F1 {row[8]:.3f}  relation F1 {row[11]:.3f}")
    temporary.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--file", type=Path, default=Path("data/test.json"))
    args = parser.parse_args()
    print(rescore(args.run, args.file))


if __name__ == "__main__":
    main()

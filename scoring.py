"""Score SciERC predictions. Run directly to retain valid items in saved responses."""

import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
from statistics import mean

from scierc import ENTITY_TYPES, RELATIONS, relation, sentences

MODES = ["zero-free", "few-free", "zero-schema", "few-schema"]


def array_schema(first, second, labels):
    index = {"type": "integer", "minimum": 0}
    item = {
        "type": "object",
        "properties": {
            first: index,
            second: index,
            "label": {"type": "string", "enum": labels},
        },
        "required": [first, second, "label"],
        "additionalProperties": False,
    }
    return {"type": "array", "items": item}


SCHEMA = {
    "type": "object",
    "properties": {
        "entities": array_schema("start", "end", ENTITY_TYPES),
        "relations": array_schema("head", "tail", RELATIONS),
    },
    "required": ["entities", "relations"],
    "additionalProperties": False,
}


def valid_items(items, spec):
    fields = spec["items"]["properties"]
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, dict) or item.keys() != fields.keys():
            return False
        if item["label"] not in fields["label"]["enum"]:
            return False
        for key in fields.keys() - {"label"}:
            value = item[key]
            if type(value) is float and value.is_integer():
                value = item[key] = int(value)
            if type(value) is not int or value < 0:
                return False
    return True


def reject_constant(value):
    raise ValueError(value)


def _validate(raw, token_count):
    try:
        output = json.loads(raw, parse_constant=reject_constant)
    except ValueError:
        return 0, None

    fields = SCHEMA["properties"]
    if not isinstance(output, dict) or output.keys() != fields.keys():
        return 1, None
    for key, spec in fields.items():
        if not valid_items(output[key], spec):
            return 1, None

    entities = output["entities"]
    for entity in entities:
        if not entity["start"] <= entity["end"] < token_count:
            return 2, output
    for link in output["relations"]:
        if max(link["head"], link["tail"]) >= len(entities):
            return 2, output
    return 3, output


def decode(raw, token_count):
    """Strict validation: an invalid item rejects the entire response."""
    stage, parsed = _validate(raw, token_count)
    return stage, parsed if stage == 3 else None


def annotations(output):
    if output is None:
        return set(), set()
    # Resolve links before deduplication: head and tail refer to the original list.
    entities = [(e["start"], e["end"], e["label"]) for e in output["entities"]]
    links = set()
    for link in output["relations"]:
        head = entities[link["head"]][:2]
        tail = entities[link["tail"]][:2]
        links.add(relation(head, tail, link["label"]))
    return set(entities), links


def micro_scores(pairs):
    hits = predicted = expected = 0
    for guesses, gold in pairs:
        hits += len(guesses & gold)
        predicted += len(guesses)
        expected += len(gold)
    precision = hits / predicted if predicted else 0
    recall = hits / expected if expected else 0
    f1 = 2 * hits / (predicted + expected) if predicted + expected else 0
    return precision, recall, f1


def summarize(records):
    rates = [mean(row["stage"] >= level for row in records) for level in (1, 2, 3)]
    entities = micro_scores(row["entities"] for row in records)
    relations = micro_scores(row["relations"] for row in records)
    latency = mean(row["ms"] for row in records)
    return [*rates, *entities, *relations, latency]


def score_output(raw, token_count, *, strict=True):
    """Return original validation stage, annotations and discarded link count."""
    stage, output = _validate(raw, token_count)
    if stage != 2:
        return stage, annotations(output), 0
    if strict:
        return stage, annotations(None), len(output["relations"])

    # Keep original indices until all relation endpoints have been resolved.
    spans = {}
    entities = set()
    for i, entity in enumerate(output["entities"]):
        start, end = entity["start"], entity["end"]
        if start <= end < token_count:
            spans[i] = (start, end)
            entities.add((start, end, entity["label"]))

    links = set()
    dropped = 0
    for link in output["relations"]:
        head, tail = link["head"], link["tail"]
        if head in spans and tail in spans:
            links.add(relation(spans[head], spans[tail], link["label"]))
        else:
            dropped += 1
    return stage, (entities, links), dropped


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
            stage, (entities, relations), dropped = score_output(record["raw"], len(tokens), strict=False)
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

import json
from statistics import mean

from scierc import ENTITY_TYPES, RELATIONS, relation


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


def decode(raw, token_count):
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
            return 2, None
    for link in output["relations"]:
        if max(link["head"], link["tail"]) >= len(entities):
            return 2, None
    return 3, output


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

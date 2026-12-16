import argparse
import csv
import hashlib
import json
import time
from itertools import islice
from pathlib import Path
from urllib.request import Request, urlopen

from scierc import sentences, test_split
from scoring import SCHEMA, annotations, decode, summarize

MODES = ["zero-free", "few-free", "zero-schema", "few-schema"]
INSTRUCTIONS = (
    "Extract scientific entities and relations from the numbered sentence. "
    "Return one JSON object with entities and relations. "
    "Start your response with { and end with }. Do not add Markdown or explanations. "
    "For an entity, start and end are the first and last token positions, both inclusive. "
    "Use one span for a multi-word term when the words together name one concept. "
    "For a relation, head and tail are positions in the entities array: "
    "0 is the first entity, 1 is the second. These are not token positions. "
    "Check that both positions exist and that they identify the intended entities. "
    "USED-FOR points from the method to what it is used for. "
    "HYPONYM-OF points from specific to general. PART-OF points from part to whole. "
    "Use empty arrays where appropriate. Schema: "
)
EXAMPLES = """
Example: 0:We 1:apply 2:beam 3:search 4:to 5:machine 6:translation 7:.
{"entities":[{"start":2,"end":3,"label":"Method"},{"start":5,"end":6,"label":"Task"}],"relations":[{"head":0,"tail":1,"label":"USED-FOR"}]}
Example: 0:Our 1:study 2:uses 3:word 4:error 5:rate 6:to 7:evaluate 8:speech 9:recognition 10:.
{"entities":[{"start":3,"end":5,"label":"Metric"},{"start":8,"end":9,"label":"Task"}],"relations":[{"head":0,"tail":1,"label":"EVALUATE-FOR"}]}
"""


def payload(tokens, mode, model):
    numbered = " ".join(f"{i}:{word}" for i, word in enumerate(tokens))
    prompt = INSTRUCTIONS + json.dumps(SCHEMA)
    if mode.startswith("few"):
        prompt += EXAMPLES
    prompt += "\nSentence: " + numbered

    request = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024},
        "stream": False,
        "keep_alive": "1m",
    }
    if mode.endswith("schema"):
        request["format"] = SCHEMA
    return request


def chat(body):
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        answer = json.load(response)
    return answer["message"]["content"], answer.get("done_reason")


def run_directory(base, path, model, count):
    code = hashlib.sha256()
    for name in ("extract.py", "scierc.py", "scoring.py"):
        code.update(Path(__file__).with_name(name).read_bytes())
    config = {
        "model": model,
        "data": hashlib.sha256(path.read_bytes()).hexdigest(),
        "code": code.hexdigest(),
        "sentences": count,
    }
    run_id = hashlib.sha256(json.dumps(config).encode()).hexdigest()[:16]
    folder = base / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    return folder


def predict(sample, mode, model, dest, backend, pause):
    if dest.exists():
        return json.loads(dest.read_text())

    doc, sentence, tokens, _ = sample
    request = payload(tokens, mode, model)
    start = time.perf_counter()
    raw, reason = backend(request)
    elapsed = (time.perf_counter() - start) * 1000
    record = dict(doc=doc, sentence=sentence, mode=mode, raw=raw, ms=elapsed, stop=reason)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(record))
    temp.replace(dest)
    print(doc, sentence, mode, round(elapsed), "ms", flush=True)
    time.sleep(pause)
    return record


def write_scores(path, results):
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "mode", "sentences", "json_valid", "schema_valid", "indices_valid",
            "entity_p", "entity_r", "entity_f1", "relation_p", "relation_r",
            "relation_f1", "mean_ms",
        ])
        for mode, records in results.items():
            scores = [round(value, 5) for value in summarize(records)]
            writer.writerow([mode, len(records), *scores])
            print(f"{mode:12}  entity F1 {scores[5]:.3f}  relation F1 {scores[8]:.3f}")
    print(path)


def run(path, limit, model, pause, backend=chat, base=Path("runs")):
    samples = list(islice(sentences(path), limit or None))
    if not samples:
        raise ValueError(f"No sentences in {path}")
    folder = run_directory(base, path, model, len(samples))
    results = {mode: [] for mode in MODES}
    predictions = []

    for i, sample in enumerate(samples):
        doc, index, tokens, (gold_entities, gold_links) = sample
        # Rotate the first condition to spread model warm-up across modes.
        first = i % len(MODES)
        for mode in MODES[first:] + MODES[:first]:
            dest = folder / f"{i}-{mode}.json"
            record = predict(sample, mode, model, dest, backend, pause)
            stage, output = decode(record["raw"], len(tokens))
            entities, links = annotations(output)
            results[mode].append({
                "stage": stage, "ms": record["ms"],
                "entities": (entities, gold_entities),
                "relations": (links, gold_links),
            })
            predictions.append(dict(doc=doc, sentence=index, mode=mode,
                                    stage=stage, tokens=tokens, output=output))

    with (folder / "predictions.jsonl").open("w") as out:
        for prediction in predictions:
            print(json.dumps(prediction), file=out)
    write_scores(folder / "scores.csv", results)
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path)
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--limit", type=int, default=1, help="sentences, 0 for all")
    parser.add_argument("--pause", type=float, default=2)
    args = parser.parse_args()
    if args.limit < 0 or args.pause < 0:
        parser.error("limit and pause must be nonnegative")
    run(args.file or test_split(), args.limit, args.model, args.pause)


if __name__ == "__main__":
    main()

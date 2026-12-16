import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlopen

ARCHIVE = "https://nlp.cs.washington.edu/sciIE/data/sciERC_processed.tar.gz"
ENTITY_TYPES = ["Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic"]
RELATIONS = [
    "USED-FOR", "FEATURE-OF", "PART-OF", "COMPARE",
    "CONJUNCTION", "EVALUATE-FOR", "HYPONYM-OF",
]


def test_split():
    data = Path("data")
    data.mkdir(exist_ok=True)
    split = data / "test.json"
    if split.exists():
        return split

    archive = data / "sciERC_processed.tar.gz"
    if not archive.exists():
        print("Downloading SciERC...", flush=True)
        partial = archive.with_suffix(".part")
        with urlopen(ARCHIVE, timeout=120) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(archive)

    with tarfile.open(archive) as files:
        for member in files:
            if member.isfile() and member.name.endswith("json/test.json"):
                with files.extractfile(member) as source:
                    content = source.read()
                json.loads(content.splitlines()[0])
                split.write_bytes(content)
                return split
    raise FileNotFoundError("Pass the processed test.json with --file")


def relation(head, tail, label):
    if label in ("COMPARE", "CONJUNCTION") and tail < head:
        head, tail = tail, head
    return (*head, *tail, label)


def sentences(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield from unpack(json.loads(line))


def unpack(document):
    # SciERC counts tokens from the beginning of the abstract.
    offset = 0
    rows = zip(document["sentences"], document["ner"], document["relations"], strict=True)
    for index, (tokens, mentions, links) in enumerate(rows):
        entities = set()
        relations = set()
        for start, end, label in mentions:
            start -= offset
            end -= offset
            if label not in ENTITY_TYPES or not 0 <= start <= end < len(tokens):
                raise ValueError(f"Invalid entity in {document['doc_key']}, sentence {index}")
            entities.add((start, end, label))

        spans = {(start, end) for start, end, _ in entities}
        for a, b, c, d, label in links:
            head = (a - offset, b - offset)
            tail = (c - offset, d - offset)
            if head not in spans or tail not in spans or label.upper() not in RELATIONS:
                raise ValueError(f"Invalid relation in {document['doc_key']}, sentence {index}")
            relations.add(relation(head, tail, label.upper()))

        yield document["doc_key"], index, tokens, (entities, relations)
        offset += len(tokens)

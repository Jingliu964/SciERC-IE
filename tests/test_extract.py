import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from extract import MODES, payload, run
from scierc import relation, sentences
from scoring import SCHEMA, decode, micro_scores

DEMO = Path(__file__).with_name("demo.jsonl")


class ExtractionTests(unittest.TestCase):
    def test_second_sentence_starts_at_zero(self):
        _, second = sentences(DEMO)
        entities, links = second[3]
        self.assertIn((0, 0, "Metric"), entities)
        self.assertEqual(links, {(0, 0, 2, 2, "EVALUATE-FOR")})

    def test_schema_changes_only_the_format_parameter(self):
        zero, few, zero_schema, few_schema = [payload(["BERT"], m, "test") for m in MODES]
        self.assertEqual(zero_schema, dict(zero, format=SCHEMA))
        self.assertEqual(few_schema, dict(few, format=SCHEMA))
        self.assertNotEqual(zero["messages"], few["messages"])
        self.assertNotIn("format", zero)
        self.assertNotIn("format", few)

    def test_validation_stages(self):
        broken_link = {"head": 0, "tail": 1, "label": "COMPARE"}
        invalid = json.dumps({"entities": [], "relations": [broken_link]})
        self.assertEqual(decode("bad", 1)[0], 0)
        self.assertEqual(decode("{}", 1)[0], 1)
        self.assertEqual(decode(invalid, 1)[0], 2)
        self.assertEqual(decode('{"entities":[],"relations":[]}', 1)[0], 3)

    def test_direction(self):
        a, b = (0, 0), (1, 1)
        for label in ("COMPARE", "CONJUNCTION"):
            self.assertEqual(relation(a, b, label), relation(b, a, label))
        self.assertNotEqual(relation(a, b, "USED-FOR"), relation(b, a, "USED-FOR"))

    def test_micro_average_counts_missed_entities(self):
        pairs = [({1, 2}, {1, 2}), ({3, 4}, {5, 6, 7, 8})]
        self.assertEqual(micro_scores(pairs), (0.5, 1/3, 0.4))

    def test_resume_after_interruption(self):
        answer = json.dumps({
            "entities": [
                {"start": 2, "end": 2, "label": "Method"},
                {"start": 4, "end": 5, "label": "Task"},
            ],
            "relations": [{"head": 0, "tail": 1, "label": "USED-FOR"}],
        })
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            args = (DEMO, 1, "mock", 0)
            first = Mock(side_effect=[(answer, "stop"), TimeoutError()])
            with self.assertRaises(TimeoutError):
                run(*args, backend=first, base=Path(tmp))
            retry = Mock(return_value=(answer, "stop"))
            folder = run(*args, backend=retry, base=Path(tmp))
            self.assertEqual(retry.call_count, 3)
            with (folder / "scores.csv").open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(float(row["entity_f1"]), 1)
                self.assertEqual(float(row["relation_f1"]), 1)

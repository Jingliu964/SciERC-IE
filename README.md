# SciERC-IE

How often does an LLM extract the right scientific entities and relations when its output is constrained to a JSON schema?

This exploratory study compares four settings of Llama 3.1 8B on 30 sentences from 30 different SciERC abstracts. Each sentence was processed under all four settings. Only 14 of the 120 responses passed all validation checks.

## Experiment

The prompt specifies inclusive token offsets for entities. Relations refer to positions in the predicted entity list. Both decoding conditions include the schema in the prompt. The constrained condition also passes it to Ollama through `format`. Few-shot prompts include two synthetic examples.

The model runs locally with temperature 0, seed 42, a 4,096-token context and a generation limit of 1,024 tokens. Each call processes one sentence without the surrounding abstract.

## Results

Micro-F1 on the same 30 sentences per condition. A valid response passes JSON parsing, schema validation and index checks.

| Prompt | Decoding | Valid | Entity F1 | Relation F1 |
|:---|:---|---:|---:|---:|
| Zero-shot | Free | 2/30 | 0.000 | 0.000 |
| Zero-shot | Schema | 2/30 | 0.000 | 0.000 |
| Few-shot | Free | 5/30 | 0.033 | 0.000 |
| Few-shot | Schema | 5/30 | 0.033 | 0.000 |

[Strict scoring](results/scores.csv) treats an invalid response as an empty prediction. Gold annotations still count toward recall. Entity matches require the exact span and type. Relation matches require both endpoint spans and the relation label, with direction ignored only for COMPARE and CONJUNCTION.

### Error analysis

Of the 106 rejected responses, 24 ended at the generation limit with incomplete JSON, one failed schema validation and 81 referenced entities outside the predicted list. For example, a response with four entities referenced entity 16. The schema requires nonnegative integers but cannot enforce the upper bound implied by the generated list in this implementation.

[Partial validation](results/scores-partial-validation.csv) retains valid items in schema-compliant responses with index errors. This diagnostic uses the same predictions.

| Prompt | Decoding | Entity F1 | Relation F1 |
|:---|:---|---:|---:|
| Zero-shot | Free | 0.043 | 0.000 |
| Zero-shot | Schema | 0.043 | 0.000 |
| Few-shot | Free | 0.091 | 0.015 |
| Few-shot | Schema | 0.099 | 0.015 |

Strict relation F1 was zero throughout. The sample is too small to establish a reliable advantage for either decoding strategy. A follow-up experiment could extract entities first and restrict relation endpoints to the resulting IDs.

## Run

Python 3.11 and the standard library are sufficient for the offline tests.

```bash
python -m unittest discover -s tests
```

For inference, start [Ollama](https://ollama.com/) locally. From the repository root, run the following commands. The second command downloads the processed SciERC test split if needed.

```bash
ollama pull llama3.1:8b
python -c "from scierc import test_split; print(test_split())"
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost python run_comparison.py --count 30 --seed 42
```

The sampler excludes one abstract used for pilot debugging. The command uses the default sampling seed. To check for the exact published sample, compare its SHA-256 with `e65b5db8c1a219084cbb16217fd4352633fa6ab82aa5560257b3c3d0cd614fb9`. Model revisions and runtime differences may affect predictions.

The sample and manifest stay in `data/`. Predictions and scores go to `runs/`. The repository includes only aggregate results and a synthetic test fixture.

### Re-score saved predictions

The comparison script writes both score tables. To regenerate only the partial-validation table without calling Ollama, pass the run directory and the original sample file to `scoring.py`:

```bash
python scoring.py runs/RUN_ID --file data/comparison-30-HASH.jsonl
```

Replace the placeholders with your local paths. The script checks the sample hash and leaves the strict scores unchanged.

To compare strict relation F1 across the four conditions from saved responses, use the same paths with `--compare-only`. This writes `comparison.csv` and `relation-f1-differences.csv` in the run directory and does not call Ollama.

```bash
python run_comparison.py --compare-only runs/RUN_ID data/comparison-30-HASH.jsonl
```

The paired bootstrap resamples abstracts with replacement (10,000 draws by default) and adjusts the intervals for six pairwise comparisons.

## Dataset

[SciERC](https://nlp.cs.washington.edu/sciIE/) — Yi Luan, Luheng He, Mari Ostendorf and Hannaneh Hajishirzi (2018). [Multi-Task Identification of Entities, Relations, and Coreference for Scientific Knowledge Graph Construction](https://aclanthology.org/D18-1360/). EMNLP.

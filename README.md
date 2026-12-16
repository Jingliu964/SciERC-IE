# SciERC-IE

Entity and relation extraction from [SciERC](https://nlp.cs.washington.edu/sciIE/) abstracts with Llama 3.1 8B.

I sampled one sentence from each of 30 abstracts and ran each sentence four times. I used zero-shot prompts and few-shot prompts with two examples, each with and without constrained decoding. All prompts included the JSON schema. For constrained decoding, I also passed it to Ollama’s `format` parameter.

## Results

In 81 of 120 responses, at least one relation pointed to an entity that the model never listed. One response listed four entities and then referred to entity 16. The schema allowed any nonnegative integer as an entity index.

With [strict scoring](results/scores.csv), one out-of-range index causes the scorer to discard the entire response. Relation F1 was zero in all four settings. I also [rescored the same predictions](results/scores-partial-validation.csv) keeping valid entries. On this sample, few-shot prompts gave higher entity F1, but relation F1 reached only 0.015.

## Run

Start [Ollama](https://ollama.com/) and run these commands from the repository root with Python 3.11.

```bash
ollama pull llama3.1:8b
python -c "from scierc import test_split; test_split()"
python run_comparison.py --count 30 --seed 42
```

The test split and sampled sentences stay in `data/`. Predictions and scores go to `runs/`.

<details>
<summary>Reproducibility and offline checks</summary>

The sampler excludes one abstract used during development. The SHA-256 of the sampled JSONL file was `e65b5db8c1a219084cbb16217fd4352633fa6ab82aa5560257b3c3d0cd614fb9`.

To reuse saved predictions, replace `RUN_ID` and `HASH` with the values from your local run.

```bash
python scoring.py runs/RUN_ID --file data/comparison-30-HASH.jsonl
python run_comparison.py --compare-only runs/RUN_ID data/comparison-30-HASH.jsonl
```

Offline tests: `python -m unittest discover -s tests`.

</details>

## Reference

Yi Luan, Luheng He, Mari Ostendorf and Hannaneh Hajishirzi (2018). [Multi-Task Identification of Entities, Relations, and Coreference for Scientific Knowledge Graph Construction](https://aclanthology.org/D18-1360/). EMNLP.

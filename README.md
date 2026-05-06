# CLEF CheckThat! Task 1 - NASA Team

This repository contains our code for CLEF CheckThat! Task 1.

## Person 1 contribution: BM25 baseline

This part implements:

- data loading
- basic preprocessing
- BM25 lexical retrieval
- title-only, abstract-only, and title+abstract ablations
- MRR@5 and Recall@K evaluation
- TREC-formatted run file generation

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Person 2 contribution: Dense retrieval

`src/dense_retrieval.py` is written so we can work with dummy data now and rerun
the same code when the official dataset becomes available. It does not hard-code
the number of papers, query IDs, or output labels.

Run on the current dummy files:

```bash
python src/dense_retrieval.py --use_dummy --split dev --top_k 100
```

This creates:

- `runs/dense_hash_dummy_dev_title_abstract.trec`
- `experiments/dense_dummy_results.csv`

When Hugging Face access is ready, use the same script with a real embedding
model:

```bash
huggingface-cli login
python src/dense_retrieval.py --lang en --split dev --encoder transformer --model_name BAAI/bge-m3 --top_k 100
```

Useful variants:

```bash
python src/dense_retrieval.py --use_dummy --mode title
python src/dense_retrieval.py --use_dummy --mode abstract
python src/dense_retrieval.py --lang de --split dev --encoder transformer --model_name BAAI/bge-m3
python src/dense_retrieval.py --lang fr --split dev --encoder transformer --model_name Qwen/Qwen3-Embedding-0.6B
```

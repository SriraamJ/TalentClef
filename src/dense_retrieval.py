import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

from evaluate import mrr_at_k, recall_at_k, save_trec_run
from load_data import load_collection, load_queries
from preprocess import clean_text


DEFAULT_MODEL = "BAAI/bge-m3"
TEXT_COLUMNS = ["text", "post", "tweet", "claim", "query"]
QUERY_ID_COLUMNS = ["index", "id", "post_id", "tweet_id", "query_id"]
DOCUMENT_ID_COLUMNS = ["pubkey", "id", "paper_id", "doc_id"]


def first_existing_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None


def value_or_empty(row, column):
    if column not in row or pd.isna(row[column]):
        return ""
    return str(row[column])


def make_dense_document_text(row, mode="title_abstract"):
    """
    Build a paper representation without assuming every field exists.

    If the official data later adds/removes fields, this keeps using whatever
    useful text columns are present instead of crashing.
    """
    title = value_or_empty(row, "title")
    abstract = value_or_empty(row, "abstract")
    venue = value_or_empty(row, "venue")
    authors = value_or_empty(row, "authors")

    if mode == "title":
        parts = [title]
    elif mode == "abstract":
        parts = [abstract]
    else:
        parts = [title, venue, abstract, authors]

    return "passage: " + ". ".join(part.strip() for part in parts if part.strip())


def make_dense_query_text(row):
    text_column = None
    for candidate in TEXT_COLUMNS:
        if candidate in row and not pd.isna(row[candidate]):
            text_column = candidate
            break

    text = value_or_empty(row, text_column) if text_column else ""
    return "query: " + text.strip()


def get_document_ids(collection_df):
    id_column = first_existing_column(collection_df, DOCUMENT_ID_COLUMNS)
    if id_column is None:
        return [f"doc_{i}" for i in range(len(collection_df))]
    return collection_df[id_column].astype(str).tolist()


def get_query_ids(query_df):
    id_column = first_existing_column(query_df, QUERY_ID_COLUMNS)
    if id_column is None:
        return [str(i) for i in range(len(query_df))]
    return query_df[id_column].astype(str).tolist()


def make_qrels(query_df):
    if "pubkey" not in query_df.columns:
        return {}

    query_ids = get_query_ids(query_df)
    labels = query_df["pubkey"].astype(str).tolist()
    return dict(zip(query_ids, labels))


def normalize_token(token):
    token = token.strip()
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    return token


def hash_token(token, dim):
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little") % dim


def encode_with_hash(texts, dim=512):
    """
    Deterministic no-download dense-ish encoder for dummy data.

    This is not the final competitive model. It lets us test the whole retrieval
    pipeline now, and the same downstream code is reused by the transformer mode.
    """
    embeddings = np.zeros((len(texts), dim), dtype=np.float32)

    for row_idx, text in enumerate(texts):
        tokens = [normalize_token(token) for token in clean_text(text).split()]
        for token in tokens:
            if token:
                embeddings[row_idx, hash_token(token, dim)] += 1.0

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def average_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def data_fingerprint(texts, ids):
    payload = json.dumps({"ids": ids, "texts": texts}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def encode_with_transformer(
    texts,
    model_name,
    batch_size,
    max_length,
    device,
    cache_path=None,
    force_recompute=False,
):
    if cache_path and cache_path.exists() and not force_recompute:
        return np.load(cache_path)

    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformer mode needs torch and transformers. Install them first, "
            "or run with --encoder hash for dummy/local testing."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    chunks = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc=f"Embedding with {model_name}"):
            batch_texts = texts[start:start + batch_size]
            batch = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            pooled = average_pool(outputs.last_hidden_state, batch["attention_mask"])
            pooled = F.normalize(pooled, p=2, dim=1)
            chunks.append(pooled.cpu())

    embeddings = torch.vstack(chunks).numpy().astype(np.float32)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)

    return embeddings


def encode_texts(
    texts,
    ids,
    encoder,
    model_name,
    batch_size,
    max_length,
    device,
    cache_dir,
    cache_label,
    force_recompute,
):
    if encoder == "hash":
        return encode_with_hash(texts)

    fingerprint = data_fingerprint(texts, ids)
    safe_model_name = model_name.replace("/", "__").replace("\\", "__")
    cache_path = Path(cache_dir) / safe_model_name / f"{cache_label}_{fingerprint}.npy"
    return encode_with_transformer(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        cache_path=cache_path,
        force_recompute=force_recompute,
    )


def retrieve_dense(query_embeddings, document_embeddings, document_ids, top_k, use_faiss=True):
    top_k = min(top_k, len(document_ids))

    if use_faiss:
        try:
            import faiss

            index = faiss.IndexFlatIP(document_embeddings.shape[1])
            index.add(document_embeddings.astype(np.float32))
            scores, indices = index.search(query_embeddings.astype(np.float32), top_k)
            backend = "faiss"
        except ImportError:
            scores = query_embeddings @ document_embeddings.T
            indices = np.argsort(-scores, axis=1)[:, :top_k]
            scores = np.take_along_axis(scores, indices, axis=1)
            backend = "numpy"
    else:
        scores = query_embeddings @ document_embeddings.T
        indices = np.argsort(-scores, axis=1)[:, :top_k]
        scores = np.take_along_axis(scores, indices, axis=1)
        backend = "numpy"

    results = {}
    result_scores = {}
    for query_row, doc_indices in enumerate(indices):
        query_id = str(query_row)
        results[query_id] = [document_ids[i] for i in doc_indices]
        result_scores[query_id] = [float(score) for score in scores[query_row]]

    return results, result_scores, backend


def select_split(train_df, dev_df, test_df, split):
    if split == "train":
        return train_df
    if split == "test":
        return test_df
    return dev_df


def default_device():
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def run_dense_retrieval(
    lang="en",
    split="dev",
    top_k=100,
    use_dummy=False,
    encoder="hash",
    model_name=DEFAULT_MODEL,
    mode="title_abstract",
    batch_size=16,
    query_max_length=128,
    doc_max_length=512,
    cache_dir="cache/dense",
    output_dir="runs",
    force_recompute=False,
    no_faiss=False,
    device=None,
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    collection_df = load_collection(use_dummy=use_dummy)
    train_df, dev_df, test_df = load_queries(lang=lang, use_dummy=use_dummy)
    query_df = select_split(train_df, dev_df, test_df, split).copy()

    document_ids = get_document_ids(collection_df)
    query_ids = get_query_ids(query_df)
    document_texts = [
        make_dense_document_text(row, mode=mode)
        for _, row in collection_df.iterrows()
    ]
    query_texts = [make_dense_query_text(row) for _, row in query_df.iterrows()]

    device = device or default_device()
    print("\nRunning dense retrieval")
    print(f"Data: {'dummy' if use_dummy else 'official'}")
    print(f"Language/split: {lang}/{split}")
    print(f"Encoder: {encoder}")
    print(f"Model: {model_name if encoder == 'transformer' else 'deterministic hash encoder'}")
    print(f"Documents: {len(document_texts)} | Queries: {len(query_texts)} | Top-k: {top_k}")

    document_embeddings = encode_texts(
        texts=document_texts,
        ids=document_ids,
        encoder=encoder,
        model_name=model_name,
        batch_size=batch_size,
        max_length=doc_max_length,
        device=device,
        cache_dir=cache_dir,
        cache_label=f"collection_{mode}",
        force_recompute=force_recompute,
    )
    query_embeddings = encode_texts(
        texts=query_texts,
        ids=query_ids,
        encoder=encoder,
        model_name=model_name,
        batch_size=batch_size,
        max_length=query_max_length,
        device=device,
        cache_dir=cache_dir,
        cache_label=f"{lang}_{split}_queries",
        force_recompute=force_recompute,
    )

    raw_results, raw_scores, backend = retrieve_dense(
        query_embeddings=query_embeddings,
        document_embeddings=document_embeddings,
        document_ids=document_ids,
        top_k=top_k,
        use_faiss=not no_faiss,
    )

    results = {query_id: raw_results[str(i)] for i, query_id in enumerate(query_ids)}
    scores = {query_id: raw_scores[str(i)] for i, query_id in enumerate(query_ids)}
    qrels = make_qrels(query_df)

    mrr5 = mrr_at_k(results, qrels, k=5) if qrels else None
    recall_k = recall_at_k(results, qrels, k=top_k) if qrels else None

    if mrr5 is not None:
        print(f"MRR@5: {mrr5:.4f}")
        print(f"Recall@{top_k}: {recall_k:.4f}")
    else:
        print("No pubkey labels found for this split; skipped MRR/Recall.")

    data_name = "dummy" if use_dummy else lang
    model_tag = "hash" if encoder == "hash" else model_name.split("/")[-1].replace("-", "_")
    run_name = f"dense_{model_tag}_{data_name}_{split}_{mode}"
    run_path = Path(output_dir) / f"{run_name}.trec"

    save_trec_run(
        results=results,
        scores=scores,
        output_path=str(run_path),
        system_name=f"NASA_DENSE_{model_tag}_{mode}",
    )

    result_row = {
        "language": lang,
        "split": split,
        "data": "dummy" if use_dummy else "official",
        "system": f"DENSE_{model_tag}_{mode}",
        "encoder": encoder,
        "model_name": model_name if encoder == "transformer" else "hash",
        "backend": backend,
        "top_k": top_k,
        "MRR@5": mrr5,
        f"Recall@{top_k}": recall_k,
        "run_file": str(run_path),
    }
    results_path = Path("experiments") / (
        "dense_dummy_results.csv" if use_dummy else f"dense_{lang}_results.csv"
    )
    pd.DataFrame([result_row]).to_csv(results_path, index=False)

    print(f"Saved run file to {run_path}")
    print(f"Saved experiment summary to {results_path}")
    return result_row


def parse_args():
    parser = argparse.ArgumentParser(description="Run dense retrieval for CheckThat Task 1.")
    parser.add_argument("--lang", default="en", choices=["en", "de", "fr"])
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--use_dummy", action="store_true")
    parser.add_argument("--encoder", default="hash", choices=["hash", "transformer"])
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--mode",
        default="title_abstract",
        choices=["title", "abstract", "title_abstract"],
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--query_max_length", type=int, default=128)
    parser.add_argument("--doc_max_length", type=int, default=512)
    parser.add_argument("--cache_dir", default="cache/dense")
    parser.add_argument("--output_dir", default="runs")
    parser.add_argument("--force_recompute", action="store_true")
    parser.add_argument("--no_faiss", action="store_true")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_dense_retrieval(
        lang=args.lang,
        split=args.split,
        top_k=args.top_k,
        use_dummy=args.use_dummy,
        encoder=args.encoder,
        model_name=args.model_name,
        mode=args.mode,
        batch_size=args.batch_size,
        query_max_length=args.query_max_length,
        doc_max_length=args.doc_max_length,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        force_recompute=args.force_recompute,
        no_faiss=args.no_faiss,
        device=args.device,
    )

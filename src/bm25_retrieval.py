import os
import argparse
import pandas as pd
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from load_data import load_collection, load_queries
from preprocess import tokenize, make_document_text
from evaluate import mrr_at_k, recall_at_k, save_trec_run


def build_bm25_index(collection_df, mode="title_abstract"):
    """
    Build BM25 index over title, abstract, or title+abstract.
    """
    pubkeys = []
    documents = []

    for _, row in collection_df.iterrows():
        pubkeys.append(row["pubkey"])
        documents.append(make_document_text(row, mode=mode))

    tokenized_documents = [tokenize(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_documents)

    return bm25, pubkeys


def retrieve_bm25(bm25, pubkeys, query_df, top_k=100):
    """
    Retrieve top_k papers for every query.
    """
    results = {}
    scores = {}

    for _, row in tqdm(query_df.iterrows(), total=len(query_df), desc="Retrieving"):
        query_id = str(row["index"])
        query_text = row["text"]

        tokenized_query = tokenize(query_text)
        doc_scores = bm25.get_scores(tokenized_query)

        top_indices = doc_scores.argsort()[::-1][:top_k]

        results[query_id] = [pubkeys[i] for i in top_indices]
        scores[query_id] = [float(doc_scores[i]) for i in top_indices]

    return results, scores


def make_qrels(dev_df):
    """
    Create query_id -> correct pubkey mapping.
    """
    qrels = {}

    for _, row in dev_df.iterrows():
        query_id = str(row["index"])
        qrels[query_id] = row["pubkey"]

    return qrels


def run_bm25_experiment(mode, lang="en", top_k=100, use_dummy=False):
    os.makedirs("runs", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    print(f"\nRunning BM25 experiment: {mode}")
    print(f"Language: {lang}")
    print(f"Top-k: {top_k}")
    print(f"Dummy data: {use_dummy}")

    collection_df = load_collection(use_dummy=use_dummy)
    train_df, dev_df, test_df = load_queries(lang=lang, use_dummy=use_dummy)

    bm25, pubkeys = build_bm25_index(collection_df, mode=mode)

    dev_results, dev_scores = retrieve_bm25(
        bm25=bm25,
        pubkeys=pubkeys,
        query_df=dev_df,
        top_k=top_k
    )

    qrels = make_qrels(dev_df)

    mrr5 = mrr_at_k(dev_results, qrels, k=5)
    recall_k = recall_at_k(dev_results, qrels, k=top_k)

    print(f"MRR@5: {mrr5:.4f}")
    print(f"Recall@{top_k}: {recall_k:.4f}")

    suffix = "dummy" if use_dummy else lang
    run_path = f"runs/bm25_{suffix}_dev_{mode}.trec"

    save_trec_run(
        results=dev_results,
        scores=dev_scores,
        output_path=run_path,
        system_name=f"NASA_BM25_{mode}"
    )

    return {
        "language": lang,
        "data": "dummy" if use_dummy else "official",
        "system": f"BM25_{mode}",
        "top_k": top_k,
        "MRR@5": mrr5,
        f"Recall@{top_k}": recall_k,
        "run_file": run_path
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run BM25 baseline for CheckThat Task 1.")
    parser.add_argument("--lang", type=str, default="en", help="Language: en, de, or fr")
    parser.add_argument("--top_k", type=int, default=100, help="Number of retrieved papers")
    parser.add_argument("--use_dummy", action="store_true", help="Use local dummy data for testing")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["title", "abstract", "title_abstract"],
        choices=["title", "abstract", "title_abstract"],
        help="Document representation modes"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    all_results = []

    for mode in args.modes:
        result = run_bm25_experiment(
            mode=mode,
            lang=args.lang,
            top_k=args.top_k,
            use_dummy=args.use_dummy
        )
        all_results.append(result)

    results_df = pd.DataFrame(all_results)

    output_name = "bm25_dummy_results.csv" if args.use_dummy else f"bm25_{args.lang}_results.csv"
    output_path = f"experiments/{output_name}"

    results_df.to_csv(output_path, index=False)

    print("\nFinal BM25 results:")
    print(results_df)

    print(f"\nSaved results to {output_path}")

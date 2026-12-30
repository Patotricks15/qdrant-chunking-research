"""Reproduce the two-dataset, query-paired chunking study."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from common import BASE, DATA, collection, load_data, metrics, search
from study import MODEL, REVISION, aggregate, chunks, encode

SEED = 2026
SAMPLE_SIZE = 1000
METHODS = ((64, 0), (64, 16), (128, 0), (128, 32))
DEPTHS = (100, 500)


def select_subset(data, sample_size=SAMPLE_SIZE, seed=SEED):
    indices = np.sort(np.random.default_rng(seed).choice(len(data["doc_ids"]), sample_size, replace=False))
    ids = [data["doc_ids"][i] for i in indices]
    chosen = set(ids)
    subset = dict(data)
    subset["docs"] = data["docs"][indices]
    subset["doc_ids"] = ids
    subset["corpus"] = [data["corpus"][i] for i in indices]
    subset["qrels"] = {qid: {doc: grade for doc, grade in rels.items() if doc in chosen}
                       for qid, rels in data["qrels"].items()}
    query_indices = [i for i, qid in enumerate(data["query_ids"]) if subset["qrels"][qid]]
    if not query_indices:
        raise ValueError("Subset has no eligible queries")
    return subset, query_indices


def bootstrap_delta(values, baseline, *, seed=SEED, replicates=10000):
    values, baseline = np.asarray(values), np.asarray(baseline)
    if values.shape != baseline.shape or values.ndim != 1 or not values.size:
        raise ValueError("Expected paired nonempty query scores")
    diff = values - baseline
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(diff), size=(replicates, len(diff)))
    lo, hi = np.quantile(diff[samples].mean(axis=1), [.025, .975])
    return [float(lo), float(hi)]


def evaluate(data, indices, rankings):
    ndcg, recall = metrics(rankings, data, indices)
    return {"ndcg10": ndcg.tolist(), "recall10": recall.tolist(),
            "returned_documents": [len(row) for row in rankings],
            "ranked_document_ids": [[data["doc_ids"][idx] for idx, _ in row] for row in rankings]}


def run_dataset(name, tokenizer, model):
    original = load_data(name)
    data, indices = select_subset(original)
    vectors = data["vectors"][indices]
    output = {"dataset": name, "source_metadata": data["metadata"],
              "embeddings_sha256": hashlib.sha256((DATA / f"{name}.npz").read_bytes()).hexdigest(),
              "selected_document_ids": data["doc_ids"],
              "eligible_query_ids": [data["query_ids"][i] for i in indices],
              "total_test_queries": len(data["query_ids"]), "methods": {}}
    with collection(data["docs"]) as collection_name:
        found, _ = search(collection_name, vectors, limit=10, exact=True)
    output["methods"]["full_document"] = {
        "vector_count": len(data["docs"]), "depths": {"10": evaluate(data, indices, found)}}
    for size, overlap in METHODS:
        texts, positions = chunks(data, size, overlap)
        print(f"{name}: encoding {len(texts)} chunks ({size}, {overlap})", flush=True)
        embeddings = encode(texts, tokenizer, model)
        with collection(embeddings) as collection_name:
            found, _ = search(collection_name, vectors, limit=max(DEPTHS), exact=True)
        depths = {}
        for depth in DEPTHS:
            ranked = aggregate([row[:depth] for row in found], positions)
            depths[str(depth)] = evaluate(data, indices, ranked)
        output["methods"][f"{size}_overlap_{overlap}"] = {
            "vector_count": len(embeddings), "depths": depths}
        print(name, size, overlap, "nDCG@10", np.mean(depths["100"]["ndcg10"]), flush=True)
    return output


def plot(result, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row, dataset in enumerate(result["datasets"]):
        baseline = dataset["methods"]["full_document"]["depths"]["10"]["ndcg10"]
        names, means, lows, highs, counts = [], [], [], [], []
        for name, method in dataset["methods"].items():
            scores = method["depths"]["10" if name == "full_document" else "100"]["ndcg10"]
            names.append(name.replace("_overlap_", " / overlap "))
            means.append(float(np.mean(scores)) - float(np.mean(baseline)))
            low, high = bootstrap_delta(scores, baseline)
            lows.append(low)
            highs.append(high)
            counts.append(method["vector_count"])
        y = np.arange(len(names))
        axes[row, 0].hlines(y, lows, highs, color="tab:blue")
        axes[row, 0].scatter(means, y, color="tab:blue", zorder=3)
        axes[row, 0].axvline(0, color="black", linewidth=.7)
        axes[row, 0].set(yticks=y, yticklabels=names, xlabel="Δ nDCG@10 vs full document (paired 95% CI)",
                         title=f'{dataset["dataset"]}: {len(baseline)} eligible queries')
        axes[row, 0].invert_yaxis()
        axes[row, 1].barh(y, counts, color="tab:orange")
        axes[row, 1].set(yticks=y, yticklabels=[], xlabel="Indexed vectors", title="Index size proxy")
        axes[row, 1].invert_yaxis()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32,
                                      local_files_only=True).eval()
    server = requests.get(BASE + "/", timeout=10)
    server.raise_for_status()
    result = {"protocol": {"seed": SEED, "subset_documents": SAMPLE_SIZE,
                            "selection": "numpy default_rng choice without replacement, sorted corpus positions",
                            "candidate_depths": list(DEPTHS), "bootstrap_replicates": 10000,
                            "bootstrap_seed": SEED, "qdrant": server.json(),
                            "python": platform.python_version(), "numpy": np.__version__,
                            "torch": torch.__version__, "transformers": transformers.__version__,
                            "model": MODEL, "revision": REVISION},
              "datasets": [run_dataset(name, tokenizer, model) for name in ("scifact", "nfcorpus")]}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.output / "summary.json").write_text(text)
    plot(result, args.output / "figure.png")
    print("summary sha256:", hashlib.sha256(text.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()

"""Compare full-document and chunk-level retrieval in local Qdrant."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common import collection, load_data, metrics, search, write_result

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def chunks(data, size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be smaller than chunk size")
    texts, doc_positions = [], []
    for i, record in enumerate(data["corpus"]):
        words = record["text"].split()
        if not words:
            words = [""]
        for start in range(0, len(words), size - overlap):
            part = words[start:start + size]
            texts.append(f'{record.get("title", "")} {" ".join(part)}'.strip())
            doc_positions.append(i)
            if start + size >= len(words):
                break
    return texts, np.asarray(doc_positions)


def encode(texts, tokenizer, model):
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    batches = []
    with torch.inference_mode():
        for offset in range(0, len(order), 32):
            batch = tokenizer([texts[i] for i in order[offset:offset + 32]],
                              return_tensors="pt", padding=True, truncation=True, max_length=256)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            batches.append(pooled.cpu().numpy().astype(np.float32))
        vectors = np.concatenate(batches, axis=0)[np.argsort(order)]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(vectors).all():
        raise ValueError("Invalid chunk embeddings")
    return vectors / norms


def aggregate(rankings, doc_positions):
    result = []
    for row in rankings:
        seen, docs = set(), []
        for chunk_id, score in row:
            doc = int(doc_positions[chunk_id])
            if doc not in seen:
                docs.append((doc, score))
                seen.add(doc)
            if len(docs) == 10:
                break
        result.append(docs)
    return result


def run(data, output):
    count = 1000
    selected_ids = set(data["doc_ids"][:count])
    query_indices = [i for i, qid in enumerate(data["query_ids"])
                     if any(doc in selected_ids for doc in data["qrels"][qid])]
    if not query_indices:
        raise ValueError("No relevant documents in selected subset")
    subset = dict(data)
    subset["docs"] = data["docs"][:count]
    subset["doc_ids"] = data["doc_ids"][:count]
    subset["corpus"] = data["corpus"][:count]
    subset["qrels"] = {qid: {doc: grade for doc, grade in labels.items() if doc in selected_ids}
                       for qid, labels in data["qrels"].items()}
    query_vectors = data["vectors"][query_indices]
    rows = []
    with collection(subset["docs"]) as name:
        full, seconds = search(name, query_vectors, limit=10, exact=True)
    ndcg, recall = metrics(full, subset, query_indices)
    rows.append({"method": "full_document", "vectors": count, "ndcg10": float(ndcg.mean()),
                 "recall10": float(recall.mean()), "ms_per_query": 1000 * seconds / len(full)})
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True).eval()
    for size, overlap in ((64, 0), (64, 16), (128, 0), (128, 32)):
        text, positions = chunks(subset, size, overlap)
        print(f"Encoding {len(text)} chunks: size={size} overlap={overlap}", flush=True)
        vectors = encode(text, tokenizer, model)
        with collection(vectors) as name:
            found, seconds = search(name, query_vectors, limit=100, exact=True)
        docs = aggregate(found, positions)
        ndcg, recall = metrics(docs, subset, query_indices)
        rows.append({"method": f"{size}_overlap_{overlap}", "vectors": len(vectors),
                     "ndcg10": float(ndcg.mean()), "recall10": float(recall.mean()),
                     "ms_per_query": 1000 * seconds / len(found)})
        print(rows[-1], flush=True)
    def draw(path):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        labels = [r["method"] for r in rows]
        for ax, metric in zip(axes, ("ndcg10", "recall10"), strict=True):
            ax.barh(labels, [r[metric] for r in rows])
            ax.set(xlabel=metric, xlim=(0, 1))
            ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
    write_result(output, {"dataset": data["name"], "subset_documents": count,
                          "included_queries": len(query_indices), "rows": rows}, draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scifact", "nfcorpus"), default="scifact")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(load_data(args.dataset), args.output)

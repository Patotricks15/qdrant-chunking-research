"""Verify saved subset identities and per-query metrics against local BEIR archives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from common import DATA, load_data, metrics
from expanded import SAMPLE_SIZE, SEED, chunks, select_subset


def verify(result):
    protocol = result["protocol"]
    if protocol["seed"] != SEED or protocol["subset_documents"] != SAMPLE_SIZE:
        raise ValueError("Unexpected sampling protocol")
    if [row["dataset"] for row in result["datasets"]] != ["scifact", "nfcorpus"]:
        raise ValueError("Missing or unexpected dataset")
    for row in result["datasets"]:
        assert row["embeddings_sha256"] == hashlib.sha256((DATA / f'{row["dataset"]}.npz').read_bytes()).hexdigest()
        data, indices = select_subset(load_data(row["dataset"]))
        assert row["selected_document_ids"] == data["doc_ids"]
        assert row["eligible_query_ids"] == [data["query_ids"][i] for i in indices]
        assert row["total_test_queries"] == len(data["query_ids"])
        doc_index = {doc: i for i, doc in enumerate(data["doc_ids"])}
        expected = {"full_document": len(data["doc_ids"])}
        for size, overlap in ((64, 0), (64, 16), (128, 0), (128, 32)):
            expected[f"{size}_overlap_{overlap}"] = len(chunks(data, size, overlap)[0])
        assert set(row["methods"]) == set(expected)
        for name, method in row["methods"].items():
            assert method["vector_count"] == expected[name]
            assert set(method["depths"]) == ({"10"} if name == "full_document" else {"100", "500"})
            for entry in method["depths"].values():
                ranked_ids = entry["ranked_document_ids"]
                assert len(ranked_ids) == len(indices)
                assert all(len(r) <= 10 and len(set(r)) == len(r) for r in ranked_ids)
                assert entry["returned_documents"] == [len(r) for r in ranked_ids]
                rankings = [[(doc_index[doc], 0.0) for doc in ranking] for ranking in ranked_ids]
                ndcg, recall = metrics(rankings, data, indices)
                np.testing.assert_allclose(ndcg, entry["ndcg10"], rtol=0, atol=1e-12)
                np.testing.assert_allclose(recall, entry["recall10"], rtol=0, atol=1e-12)
        print(f'{row["dataset"]}: verified {len(indices)} queries and {len(expected)} methods')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    verify(json.loads(args.summary.read_text()))

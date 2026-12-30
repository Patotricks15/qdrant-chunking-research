import unittest

import numpy as np

from expanded import bootstrap_delta, evaluate, select_subset


class ExpandedStudyTests(unittest.TestCase):
    def test_subset_restricts_qrels_and_preserves_vector_order(self):
        data = {"doc_ids": ["a", "b", "c"], "docs": np.eye(3),
                "corpus": [{"id": x} for x in "abc"], "query_ids": ["q", "r"],
                "qrels": {"q": {"a": 1, "b": 2, "c": 1}, "r": {"a": 1}}}
        subset, indices = select_subset(data, sample_size=2, seed=2026)
        ids = subset["doc_ids"]
        self.assertEqual(len(ids), 2)
        self.assertEqual(subset["corpus"], [data["corpus"][data["doc_ids"].index(x)] for x in ids])
        np.testing.assert_array_equal(subset["docs"], data["docs"][[data["doc_ids"].index(x) for x in ids]])
        self.assertEqual(subset["qrels"]["q"], {x: data["qrels"]["q"][x] for x in ids})
        self.assertEqual(indices, [i for i, q in enumerate(data["query_ids"]) if subset["qrels"][q]])

    def test_paired_bootstrap_and_mismatched_inputs(self):
        self.assertEqual(bootstrap_delta([.2, .8], [.2, .8]), [0, 0])
        for bound in bootstrap_delta([.3, .3], [.1, .1]):
            self.assertAlmostEqual(bound, .2)
        with self.assertRaises(ValueError):
            bootstrap_delta([1], [1, 2])

    def test_recorded_rankings_and_scores_share_document_mapping(self):
        data = {"doc_ids": ["a", "b"], "query_ids": ["q"],
                "qrels": {"q": {"b": 1}}}
        result = evaluate(data, [0], [[(1, .9), (0, .1)]])
        self.assertEqual(result["ranked_document_ids"], [["b", "a"]])
        self.assertEqual(result["ndcg10"], [1.0])
        self.assertEqual(result["recall10"], [1.0])
        self.assertEqual(result["returned_documents"], [2])


if __name__ == "__main__":
    unittest.main()

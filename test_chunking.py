import unittest

from study import aggregate, chunks


class ChunkingTests(unittest.TestCase):
    def test_overlap_preserves_document_mapping(self):
        data = {"corpus": [{"title": "Title", "text": "a b c d e"}]}
        text, positions = chunks(data, 3, 1)
        self.assertEqual(text, ["Title a b c", "Title c d e"])
        self.assertEqual(positions.tolist(), [0, 0])

    def test_aggregate_deduplicates_before_top_ten(self):
        import numpy as np

        rankings = [[(0, .9), (1, .8), (2, .7)]]
        self.assertEqual(aggregate(rankings, np.array([4, 4, 7])), [[(4, .9), (7, .7)]])

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            chunks({"corpus": []}, 3, 3)
        with self.assertRaises(ValueError):
            chunks({"corpus": []}, 0, 0)


if __name__ == "__main__":
    unittest.main()

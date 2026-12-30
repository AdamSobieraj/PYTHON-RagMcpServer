"""Unit tests for the BM25 domain index: tokenizer, scoring, and persistence round-trips."""

import math
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from rag_mcp_server.domain.bm25 import K1, B, Bm25Index, index_path_for, tokenize

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5)

CORPUS = [
    ("p1", "ISO 20022 standard"),
    ("p2", "MT103 wiadomość"),
]


class TokenizeTests(unittest.TestCase):
    def test_empty_text_yields_no_tokens(self) -> None:
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   "), [])

    def test_drops_short_tokens_and_stopwords(self) -> None:
        # "a" is a stopword, single characters are too short, the rest survives
        self.assertEqual(tokenize("A b c dla ISO standard"), ["iso", "standard"])

    def test_nfkd_fold_and_ascii(self) -> None:
        self.assertEqual(tokenize("Wiadomość MT103"), ["wiadomosc", "mt103"])


class Bm25ScoringTests(unittest.TestCase):
    def _built(self) -> Bm25Index:
        index = Bm25Index("test_collection")
        index.build(CORPUS)
        return index

    def test_build_populates_statistics(self) -> None:
        index = self._built()
        self.assertEqual(index.n_docs, 2)
        self.assertGreater(index.avgdl, 0.0)
        self.assertEqual(sorted(index.vocab), ["20022", "iso", "mt103", "standard", "wiadomosc"])

    def test_idf_is_zero_for_unknown_token(self) -> None:
        self.assertEqual(self._built().idf("nieobecny"), 0.0)

    def test_idf_matches_formula(self) -> None:
        index = self._built()
        expected = math.log(1.0 + (index.n_docs - 1 + 0.5) / (1 + 0.5))
        self.assertAlmostEqual(index.idf("iso"), expected)

    def test_point_weights_empty_text(self) -> None:
        self.assertEqual(self._built().point_weights("   "), ([], []))

    def test_point_weights_unknown_tokens_only(self) -> None:
        self.assertEqual(self._built().point_weights("zzz qqq xxx"), ([], []))

    def test_point_weights_returns_matching_pairs(self) -> None:
        indices, values = self._built().point_weights("ISO 20022 standard")
        self.assertEqual(len(indices), len(values))
        self.assertGreater(len(indices), 0)
        self.assertTrue(all(v > 0.0 for v in values))
        self.assertEqual(indices, sorted(indices))  # deterministic vocab order

    def test_encode_query_counts_term_frequencies(self) -> None:
        index = self._built()
        indices, values = index.encode_query("iso iso standard")
        # alphabetical token order: iso (tf=2), standard (tf=1)
        self.assertEqual(values, [2.0, 1.0])
        self.assertEqual(indices, [index.vocab["iso"], index.vocab["standard"]])

    def test_encode_query_empty_or_unknown(self) -> None:
        self.assertEqual(self._built().encode_query(""), ([], []))
        self.assertEqual(self._built().encode_query("zzz qqq"), ([], []))

    def test_encode_query_before_build_is_empty(self) -> None:
        self.assertEqual(Bm25Index("c").encode_query("ISO 20022"), ([], []))


class Bm25PersistenceTests(unittest.TestCase):
    def _built(self) -> Bm25Index:
        index = Bm25Index("test_collection")
        index.build(CORPUS)
        return index

    def test_to_dict_contains_full_state(self) -> None:
        data = self._built().to_dict(created_at=FIXED_NOW)
        self.assertEqual(data["collection"], "test_collection")
        self.assertEqual(data["created_at"], FIXED_NOW.isoformat())
        self.assertEqual(data["n_docs"], 2)
        self.assertEqual(data["k1"], K1)
        self.assertEqual(data["b"], B)
        self.assertEqual(data["vocab"], {"iso": 1, "20022": 0, "standard": 3, "mt103": 2, "wiadomosc": 4})

    def test_save_load_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "index.json"
            self._built().save(path, created_at=FIXED_NOW)
            loaded = Bm25Index.load(path)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.collection, "test_collection")
        self.assertEqual(loaded.vocab, self._built().vocab)
        self.assertEqual(loaded.n_docs, 2)
        self.assertEqual(loaded.k1, K1)
        self.assertEqual(loaded.b, B)
        # query-time behavior survives the round trip
        original, revived = self._built(), loaded
        self.assertEqual(revived.encode_query("iso standard"), original.encode_query("iso standard"))

    def test_load_missing_file_returns_none(self) -> None:
        self.assertIsNone(Bm25Index.load(Path("/tmp/no-such-bm25-index.json")))

    def test_load_corrupt_file_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            path.write_text("{not valid json", encoding="utf-8")
            self.assertIsNone(Bm25Index.load(path))

    def test_from_dict_missing_fields_falls_back_to_defaults(self) -> None:
        index = Bm25Index.from_dict({})
        self.assertEqual(index.collection, "")
        self.assertEqual(index.vocab, {})
        self.assertEqual(index.n_docs, 0)
        self.assertEqual(index.k1, K1)
        self.assertEqual(index.b, B)

    def test_from_dict_ignores_invalid_field_types(self) -> None:
        index = Bm25Index.from_dict(
            {
                "collection": 42,
                "k1": "high",
                "n_docs": True,  # bool is an int subclass -- must be rejected
                "vocab": {"iso": "not-a-number"},
            }
        )
        self.assertEqual(index.collection, "")
        self.assertEqual(index.k1, K1)
        self.assertEqual(index.n_docs, 0)
        self.assertEqual(index.vocab, {})

    def test_index_path_for_is_collection_scoped(self) -> None:
        self.assertTrue(index_path_for("alpha").name.endswith("alpha.bm25.json"))
        self.assertNotEqual(index_path_for("alpha"), index_path_for("beta"))


if __name__ == "__main__":
    unittest.main()

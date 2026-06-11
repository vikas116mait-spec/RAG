from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from rag.embeddings import FastEmbedder, HashingEmbedder, make_embedder
from rag.milvus_store import _collection_embedding_dim, _milvus_index_type, _milvus_search_params


class EmbeddingConfigTests(unittest.TestCase):
    def test_hashing_embedder_supports_batches(self) -> None:
        embedder = HashingEmbedder(dimension=8)

        vectors = embedder.embed_many(["alpha beta", "gamma"])

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 8)
        self.assertEqual(len(vectors[1]), 8)

    def test_factory_can_select_hashing_without_fastembed_dependency(self) -> None:
        with patch.dict(os.environ, {"RAG_EMBEDDING_PROVIDER": "hashing", "RAG_HASH_EMBED_DIM": "16"}):
            embedder = make_embedder()

        self.assertIsInstance(embedder, HashingEmbedder)
        self.assertEqual(embedder.dimension, 16)

    def test_hashing_query_and_document_embedding_paths_match(self) -> None:
        embedder = HashingEmbedder(dimension=8)

        self.assertEqual(embedder.embed_query("alpha"), embedder.embed("alpha"))
        self.assertEqual(embedder.embed_documents(["alpha"]), embedder.embed_many(["alpha"]))

    def test_fastembed_factory_reads_accuracy_options_without_loading_model(self) -> None:
        with patch.dict(
            os.environ,
            {
                "RAG_EMBEDDING_PROVIDER": "fastembed",
                "RAG_EMBEDDING_MODEL": "mixedbread-ai/mxbai-embed-large-v1",
                "RAG_EMBEDDING_BATCH_SIZE": "16",
                "RAG_EMBEDDING_PROVIDERS": "CUDAExecutionProvider,CPUExecutionProvider",
                "RAG_EMBEDDING_CUDA": "true",
                "RAG_EMBEDDING_DEVICE_IDS": "0,2",
            },
        ):
            embedder = make_embedder()

        self.assertIsInstance(embedder, FastEmbedder)
        self.assertEqual(embedder.model_name, "mixedbread-ai/mxbai-embed-large-v1")
        self.assertEqual(embedder.batch_size, 16)
        self.assertEqual(embedder.providers, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertTrue(embedder.cuda)
        self.assertEqual(embedder.device_ids, [0, 2])

    def test_collection_dimension_parser_reads_milvus_description(self) -> None:
        description = {
            "fields": [
                {"name": "id", "params": {}},
                {"name": "embedding", "params": {"dim": "384"}},
            ]
        }

        self.assertEqual(_collection_embedding_dim(description), 384)

    def test_milvus_diskann_search_params_include_search_list(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MILVUS_INDEX_TYPE": "DISKANN",
                "MILVUS_METRIC_TYPE": "COSINE",
                "MILVUS_DISKANN_SEARCH_LIST": "300",
            },
        ):
            params = _milvus_search_params(limit=160)

        self.assertEqual(params, {"metric_type": "COSINE", "params": {"search_list": 300}})

    def test_milvus_diskann_search_list_is_at_least_limit(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MILVUS_INDEX_TYPE": "DISKANN",
                "MILVUS_DISKANN_SEARCH_LIST": "5",
            },
        ):
            params = _milvus_search_params(limit=20)

        self.assertEqual(params["params"]["search_list"], 20)

    def test_milvus_index_type_defaults_to_diskann(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_milvus_index_type(), "DISKANN")


if __name__ == "__main__":
    unittest.main()

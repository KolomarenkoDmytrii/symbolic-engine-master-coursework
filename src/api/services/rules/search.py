"""Search functionality for rules using BM25 ranking."""

from __future__ import annotations

import re
import logging
from typing import Optional, Callable

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from ....rules_extraction.models import FileProcessResult

logger = logging.getLogger(__name__)


BM25CacheKey = tuple[int, tuple[tuple[str, str], ...]]
"""Type alias for the BM25 cache key: (top_k, tuple of (source_path, content))"""


def bm25_tokens(text: str) -> list[str]:
    """Tokenizes text for BM25, preserving parameter names (e.g., FS_THR_ENABLE).

    Args:
        text (str): The string to tokenize.

    Returns:
        list[str]: A list of alphanumeric tokens.
    """
    return re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", text.lower())

# pylint: disable=too-few-public-methods
class RuleSearcher:
    """Handles BM25-based search and ranking of rule records.

    Attributes:
        _bm25_cache (Optional[tuple[BM25CacheKey, BM25Retriever]]):
            A combined cache of the key and the retriever instance.
    """

    def __init__(self) -> None:
        """Initializes the RuleSearcher with an empty cache."""
        self._bm25_cache: Optional[tuple[BM25CacheKey, BM25Retriever]] = None

    def rank_records(
        self,
        records: list[FileProcessResult],
        query: str,
        top_k: int,
        text_provider_callback: Callable,
    ) -> list[FileProcessResult]:
        """Ranks rule records based on the query using BM25.

        Args:
            records: List of all indexed rule records.
            query: The search query.
            top_k: Number of results to return.
            text_provider_callback: A callback function that takes a record
                and returns its searchable text string.

        Returns:
            A list of the top-ranked records.
        """
        if top_k <= 0:
            return []

        # Combine filtering and text construction into one pass
        searchable_records = [
            (record, text)
            for record in records
            if record.get("rule_count", 0) > 0
            if (text := text_provider_callback(record))
        ]

        if not searchable_records or not bm25_tokens(query):
            return []

        # Build the cache key
        cache_key: BM25CacheKey = (
            top_k,
            tuple(
                (str(record.get("source_path", "")), text)
                for record, text in searchable_records
            ),
        )

        # Update cache if key has changed or cache is empty
        if self._bm25_cache is None or self._bm25_cache[0] != cache_key:
            documents = [
                Document(page_content=text, metadata={"record_index": index})
                for index, (_, text) in enumerate(searchable_records)
            ]
            retriever = BM25Retriever.from_documents(
                documents,
                k=min(top_k, len(documents)),
                preprocess_func=bm25_tokens,
            )
            self._bm25_cache = (cache_key, retriever)

        retriever = self._bm25_cache[1]
        hits = retriever.invoke(query)
        query_terms = set(bm25_tokens(query))
        ranked: list[FileProcessResult] = []

        for hit in hits:
            index = hit.metadata.get("record_index")
            if not isinstance(index, int):
                continue

            # Verify that the hit contains at least one of the query terms
            # to avoid low-quality BM25 matches
            if not query_terms.intersection(bm25_tokens(hit.page_content)):
                continue

            ranked.append(searchable_records[index][0])

        return ranked

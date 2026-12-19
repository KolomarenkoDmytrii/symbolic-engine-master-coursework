"""Graph search service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import asyncio
import logging

import retrico
from retrico.store.config import BaseStoreConfig

from ..schemas import GraphResponse, FactEntry
from ...config import ExtractionSettings, GraphSearchSettings

logger = logging.getLogger(__name__)

GraphStoreConfig = (
    retrico.FalkorDBLiteConfig
    | retrico.FalkorDBConfig
    | retrico.Neo4jConfig
    | retrico.MemgraphConfig
)


# pylint: disable=too-few-public-methods
@runtime_checkable
class EntityResult(Protocol):
    """Structural type for an entity returned in a graph result."""

    label: str
    entity_type: str


# pylint: disable=too-few-public-methods
@runtime_checkable
class RelationResult(Protocol):
    """Structural type for a relation returned in a graph result."""

    relation_type: str
    head_text: str | None
    tail_text: str | None


# pylint: disable=too-few-public-methods
@runtime_checkable
class SubgraphResult(Protocol):
    """Structural type for a graph result's subgraph."""

    entities: Sequence[EntityResult]
    relations: Sequence[RelationResult]


# pylint: disable=too-few-public-methods
@runtime_checkable
class FusionResult(Protocol):
    """Structural type for a fused search result."""

    subgraph: SubgraphResult


# pylint: disable=too-few-public-methods
class PipeContext(Protocol):
    """Structural type for the context returned by the search executor."""

    def get(self, key: str) -> object | None:
        """Return a context value, or None if the key is absent."""


# pylint: disable=too-few-public-methods
class SearchExecutor(Protocol):
    """Structural type for a built RetriCo search executor."""

    def run(self, inputs: Mapping[str, str]) -> PipeContext:
        """Run the search pipeline and return its context."""


# pylint: disable=too-few-public-methods
class GraphService:
    """Searches a RetriCo knowledge graph and serializes results for the API.

    Builds a fused search pipeline with entity-embedding and community
    retrieval. Search results are normalized and serialized as graph facts
    for the `/graph/query` endpoint.
    """

    def __init__(
        self,
        graph_store_config: BaseStoreConfig,
        extraction_settings: ExtractionSettings,
        graph_search_settings: GraphSearchSettings,
    ) -> None:
        """Initializes the graph service from a graph repository and settings.

        Args:
            graph_store_config: BaseStoreConfig:
                Configured RetriCo graph store used by search pipelines.
            extraction_settings (config.ExtractionSettings):
                Extraction settings containing entity and relation labels.
            graph_search_settings (config.GraphSearchSettings): Graph search settings
                that describe search parameters, embedding store names and embedding models.
        """
        self._graph_config = graph_store_config
        self._entity_labels = tuple(extraction_settings.entity_labels or ())
        self._graph_search_settings = graph_search_settings
        self._search_executor: retrico.RetriCoFusedSearch | None = None

    def _get_search_executor(self) -> retrico.RetriCoFusedSearch:
        """Builds and caches the fused entity and community search executor.

        The entity branch uses query parsing and entity-embedding retrieval.
        The community branch uses community retrieval. Their results are fused
        using reciprocal-rank fusion.

        Returns:
            retrico.RetriCoFusedSearch: A built RetriCo executor ready to run graph searches.
        """

        if self._search_executor is not None:
            return self._search_executor

        entity_search = retrico.RetriCoSearch(name="entity_embedding_search")
        entity_search.graph_store(self._graph_config)
        entity_search.vector_store(retrico.GraphDBVectorConfig())
        entity_search.query_parser(
            method="gliner",
            labels=list(self._entity_labels),
        )
        entity_search.entity_embedding_retriever(
            top_k=self._graph_search_settings.ENTITY_TOP_K,
            max_hops=self._graph_search_settings.ENTITY_MAX_HOPS,
            vector_index_name=self._graph_search_settings.ENTITY_VECTOR_INDEX,
            embedding_method=self._graph_search_settings.EMBEDDING_METHOD,
            model_name=self._graph_search_settings.EMBEDDING_MODEL,
        )

        community_search = retrico.RetriCoSearch(name="community_search")
        community_search.graph_store(self._graph_config)
        community_search.vector_store(retrico.GraphDBVectorConfig())
        community_search.community_retriever(
            top_k=self._graph_search_settings.COMMUNITY_TOP_K,
            max_hops=self._graph_search_settings.COMMUNITY_MAX_HOPS,
            vector_index_name=self._graph_search_settings.COMMUNITY_VECTOR_INDEX,
        )

        fused_search = retrico.RetriCoFusedSearch(
            entity_search,
            community_search,
            strategy="rrf",
            top_k=self._graph_search_settings.FUSION_TOP_K,
        )

        # self._search_executor = fused_search.build()
        self._search_executor = fused_search
        return self._search_executor

    async def search(self, query: str) -> GraphResponse:
        """Searches the graph and returns the retrieved facts.

        Runs the synchronous RetriCo executor in a worker thread, normalizes
        its graph context, and serializes the resulting nodes and relations.
        This method is called by the `/graph/query` endpoint.

        Args:
            query (str): Natural-language query to search for.

        Returns:
            GraphResponse: A response containing serialized
                graph facts. An empty or whitespace-only query returns an empty facts response.

        Raises:
            ValueError: If search execution, result normalization, or
                serialization fails.
        """
        if not query.strip():
            return GraphResponse(facts=[])

        try:
            search_executor = self._get_search_executor().build()
            context = await asyncio.to_thread(
                search_executor.run,
                {"query": query.strip()},
            )
            raw_result = context.get("fusion_result")
            if raw_result is None:
                raise ValueError("RetriCo context has no fusion_result.")

            return self._serialize(raw_result["subgraph"])

        except Exception as exc:
            logger.exception("Graph search failed for query=%r", query)
            raise ValueError(f"Graph search failed: {exc}") from exc

    @staticmethod
    def _serialize(subgraph: SubgraphResult) -> GraphResponse:
        """Converts normalized graph nodes and relations into API facts.

        Nodes become facts keyed by entity type. Relations become facts keyed
        by a normalized predicate, with their head and tail as arguments when
        available.

        Args:
            subgraph (SubgraphResult): Mapping containing `nodes` and `relations` lists.

        Returns:
            GraphResponse: A response containing the serialized facts.
        """
        facts: list[FactEntry] = []

        for entity in subgraph.entities:
            facts.append(FactEntry(predicate=entity.entity_type, args=[entity.label]))

        for relation in subgraph.relations:
            predicate = relation.relation_type.strip().lower().replace(" ", "_")
            args = [
                value
                for value in (relation.head_text, relation.tail_text)
                if value is not None
            ]
            facts.append(FactEntry(predicate=predicate, args=args))

        return GraphResponse(facts=facts)

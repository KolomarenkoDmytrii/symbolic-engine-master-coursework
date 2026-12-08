from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any
from ..schemas import GraphResponse

import retrico

from ...config import ExtractionSettings

logger = logging.getLogger(__name__)

ENTITY_VECTOR_INDEX = "entity_embeddings"
COMMUNITY_VECTOR_INDEX = "community_embeddings"

ENTITY_TOP_K = 10
COMMUNITY_TOP_K = 5
FUSION_TOP_K = 20
ENTITY_MAX_HOPS = 2
COMMUNITY_MAX_HOPS = 2

EMBEDDING_METHOD = "sentence_transformer"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def to_plain_data(value: Any) -> Any:
    """Recursively convert models, custom objects, and containers to plain Python data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Mapping):
        return {str(key): to_plain_data(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_plain_data(item) for item in value]

    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return to_plain_data(model_dump())

    model_dict = getattr(value, "dict", None)
    if callable(model_dict):
        return to_plain_data(model_dict())

    object_dict = getattr(value, "__dict__", None)
    if isinstance(object_dict, dict):
        return to_plain_data(object_dict)

    return str(value)


def first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Return the first non-None value for the given keys."""
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def node_key(node: Mapping[str, Any]) -> str:
    """Extract a stable string identifier from a graph node."""
    properties = node.get("properties")
    if not isinstance(properties, Mapping):
        properties = {}

    for source in (node, properties):
        for key in ("id", "element_id", "node_id", "text", "name"):
            value = source.get(key)
            if value is not None and not isinstance(value, (Mapping, list, tuple)):
                return str(value)

    raise ValueError("Graph node has no usable identifier.")


def node_labels(node: Mapping[str, Any]) -> set[str]:
    """Extract normalized labels and entity types from a graph node."""
    properties = node.get("properties")
    if not isinstance(properties, Mapping):
        properties = {}

    values: list[Any] = []

    for source in (node, properties):
        for key in ("labels", "label", "entity_type", "type"):
            value = source.get(key)
            if isinstance(value, (list, tuple, set, frozenset)):
                values.extend(value)
            elif value is not None:
                values.append(value)

    return {
        str(value).strip().casefold()
        for value in values
        if value is not None and str(value).strip()
    }


def _node_aliases(node: Mapping[str, Any]) -> set[str]:
    """Collect identifiers that may appear in relation endpoints."""
    properties = node.get("properties")
    if not isinstance(properties, Mapping):
        properties = {}

    aliases: set[str] = set()
    for source in (node, properties):
        for key in ("id", "element_id", "node_id", "text", "name"):
            value = source.get(key)
            if value is not None and not isinstance(value, (Mapping, list, tuple)):
                aliases.add(str(value))

    try:
        aliases.add(node_key(node))
    except ValueError:
        pass

    return aliases


def _add_node_alias(
    aliases: dict[str, str | None],
    alias: Any,
    canonical_key: str,
    *,
    case_insensitive: bool = False,
) -> None:
    if alias is None:
        return

    value = str(alias).strip()
    if not value:
        return

    _record_alias(aliases, value, canonical_key)

    if case_insensitive:
        _record_alias(aliases, value.casefold(), canonical_key)


def _relation_label_key(value: Any) -> str:
    """Normalize labels such as 'born in' and 'BORN_IN' identically."""
    return " ".join(str(value).strip().casefold().replace("_", " ").split())


def normalize_endpoint(
    endpoint: Any,
    aliases: Mapping[str, str | None],
) -> str | None:
    """Resolve a relation endpoint to a canonical node key."""
    if isinstance(endpoint, Mapping):
        endpoint = first_present(
            endpoint,
            (
                "id",
                "element_id",
                "node_id",
                "entity_id",
                "uuid",
                "text",
                "name",
            ),
        )

    if endpoint is None:
        return None

    value = str(endpoint).strip()
    if not value:
        return None

    # Check exact IDs/text first; fall back to case-insensitive text aliases.
    if value in aliases:
        return aliases[value]

    return aliases.get(value.casefold(), value)


def _graph_payload(value: Any) -> Any:
    """Unwrap common RetriCo result wrappers until graph data is found."""
    data = to_plain_data(value)

    for _ in range(5):
        if not isinstance(data, Mapping):
            return data

        if any(key in data for key in ("nodes", "entities", "relations", "edges")):
            return data

        nested = first_present(data, ("subgraph", "context", "result", "data"))
        if nested is None:
            return data

        data = nested

    return data


def normalize_graph_result(raw: Any) -> dict[str, list[dict[str, Any]]]:
    """Normalize graph-like data to {'nodes': [...], 'relations': [...]}."""
    data = _graph_payload(raw)

    if isinstance(data, list):
        nodes_data: Any = data
        relations_data: Any = []
    elif isinstance(data, Mapping):
        nodes_data = data.get("nodes") or data.get("entities") or []
        relations_data = (
            data.get("relations")
            or data.get("edges")
            or data.get("relationships")
            or []
        )
    else:
        raise TypeError(f"Unexpected graph result type: {type(data).__name__}")

    if not isinstance(nodes_data, list):
        raise TypeError("Graph nodes must be a list.")

    if not isinstance(relations_data, list):
        raise TypeError("Graph relations must be a list.")

    nodes = [
        node for item in nodes_data if isinstance((node := to_plain_data(item)), dict)
    ]
    relations = [
        relation
        for item in relations_data
        if isinstance((relation := to_plain_data(item)), dict)
    ]

    return {"nodes": nodes, "relations": relations}


def _record_alias(
    aliases: dict[str, str | None],
    alias: str,
    canonical_key: str,
) -> None:
    """Store an endpoint alias, marking collisions as ambiguous."""
    previous = aliases.get(alias)

    if previous is None and alias in aliases:
        return

    if previous is not None and previous != canonical_key:
        aliases[alias] = None
        return

    aliases[alias] = canonical_key


def filter_graph_to_copter_schema(
    graph_result: Mapping[str, Any],
    entity_labels: Sequence[str],
    relation_labels: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Keep schema-compliant nodes and relations whose endpoints are retained."""
    allowed_entity_labels = {
        str(label).strip().casefold()
        for label in entity_labels
        if label is not None and str(label).strip()
    }
    allowed_relation_labels = {
        _relation_label_key(label)
        for label in relation_labels
        if label is not None and str(label).strip()
    }

    normalized = normalize_graph_result(graph_result)

    nodes: list[dict[str, Any]] = []
    aliases: dict[str, str | None] = {}
    allowed_keys: set[str] = set()

    for node in normalized["nodes"]:
        if not node_labels(node).intersection(allowed_entity_labels):
            continue

        try:
            canonical_key = node_key(node)
        except ValueError:
            logger.debug("Skipping graph node without a usable identifier.")
            continue

        nodes.append(node)
        allowed_keys.add(canonical_key)

        # Preserve the aliases already collected by the existing helper.
        for alias in _node_aliases(node):
            _add_node_alias(aliases, alias, canonical_key)

        # RetriCo entities commonly identify endpoints by their text. Add
        # common text/name fields as case-insensitive aliases as well.
        for key in ("text", "name", "canonical_name"):
            _add_node_alias(
                aliases,
                node.get(key),
                canonical_key,
                case_insensitive=True,
            )

        properties = node.get("properties")
        if isinstance(properties, Mapping):
            for key in ("text", "name", "canonical_name"):
                _add_node_alias(
                    aliases,
                    properties.get(key),
                    canonical_key,
                    case_insensitive=True,
                )

    relations: list[dict[str, Any]] = []

    for index, relation in enumerate(normalized["relations"]):
        relation_type = first_present(
            relation,
            ("type", "label", "relation", "predicate", "relation_type"),
        )
        if relation_type is None:
            logger.debug("Dropping relation %d: missing relation type.", index)
            continue

        normalized_type = _relation_label_key(relation_type)
        if normalized_type not in allowed_relation_labels:
            logger.debug(
                "Dropping relation %d: type %r does not match an allowed label.",
                index,
                relation_type,
            )
            continue

        # Skip missing/empty values so a null `head` or `tail` does not hide
        # a populated fallback such as `head_text` or `tail_text`.
        head = next(
            (
                relation[key]
                for key in (
                    "head",
                    "source",
                    "from",
                    "start",
                    "start_node",
                    "head_id",
                    "head_entity_id",
                    "head_text",
                )
                if relation.get(key) is not None and relation.get(key) != ""
            ),
            None,
        )
        tail = next(
            (
                relation[key]
                for key in (
                    "tail",
                    "target",
                    "to",
                    "end",
                    "end_node",
                    "tail_id",
                    "tail_entity_id",
                    "tail_text",
                )
                if relation.get(key) is not None and relation.get(key) != ""
            ),
            None,
        )

        head_key = normalize_endpoint(head, aliases)
        tail_key = normalize_endpoint(tail, aliases)

        if head_key in allowed_keys and tail_key in allowed_keys:
            relations.append(relation)
        else:
            # Avoid logging the relation's text/content; the endpoint
            # resolutions and retained-node count are usually enough to debug.
            logger.debug(
                "Dropping relation %d: endpoint resolution failed "
                "(head_resolved=%s, tail_resolved=%s, retained_nodes=%d).",
                index,
                head_key in allowed_keys if head_key is not None else False,
                tail_key in allowed_keys if tail_key is not None else False,
                len(allowed_keys),
            )

    return {"nodes": nodes, "relations": relations}


def graph_atom_values(graph_result: Mapping[str, Any]) -> set[str]:
    """Extract unique node identifiers, labels, properties, and relation values."""
    normalized = normalize_graph_result(graph_result)
    values: set[str] = set()

    for node in normalized["nodes"]:
        try:
            values.add(node_key(node))
        except ValueError:
            pass

        values.update(node_labels(node))

        properties = node.get("properties")
        if isinstance(properties, Mapping):
            for value in properties.values():
                if isinstance(value, str):
                    values.add(value)

    for relation in normalized["relations"]:
        relation_type = first_present(
            relation,
            ("type", "label", "relation", "predicate", "relation_type"),
        )
        if relation_type is not None:
            values.add(str(relation_type))

        for endpoint_key in (
            "head",
            "source",
            "from",
            "start",
            "start_node",
            "tail",
            "target",
            "to",
            "end",
            "end_node",
        ):
            endpoint = relation.get(endpoint_key)
            if isinstance(endpoint, str):
                values.add(endpoint)
            elif isinstance(endpoint, Mapping):
                try:
                    values.add(node_key(endpoint))
                except ValueError:
                    pass

    return values


def _context_get(ctx: Any, key: str) -> Any:
    """Read a value from a mapping-like RetriCo PipeContext."""
    getter = getattr(ctx, "get", None)
    if callable(getter):
        try:
            return getter(key)
        except (KeyError, TypeError, AttributeError):
            return None

    if isinstance(ctx, Mapping):
        return ctx.get(key)

    return None


def _extract_subgraph(result: Any) -> dict[str, list[dict[str, Any]]]:
    """Normalize a retrieval result, preferring its subgraph field."""
    data = to_plain_data(result)

    if isinstance(data, Mapping) and data.get("subgraph") is not None:
        data = data["subgraph"]

    return normalize_graph_result(data)


def _merge_graphs(
    graphs: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Merge fallback retrieval graphs while deduplicating nodes and relations."""
    nodes_by_key: dict[str, dict[str, Any]] = {}
    anonymous_nodes: list[dict[str, Any]] = []
    relations_by_key: dict[str, dict[str, Any]] = {}
    anonymous_relations: list[dict[str, Any]] = []

    for graph in graphs:
        normalized = normalize_graph_result(graph)

        for node in normalized["nodes"]:
            try:
                key = node_key(node)
            except ValueError:
                anonymous_nodes.append(node)
                continue
            nodes_by_key.setdefault(key, node)

        for relation in normalized["relations"]:
            key = (
                str(relation.get("id"))
                if relation.get("id") is not None
                else repr(sorted(relation.items(), key=lambda item: str(item[0])))
            )
            if relation.get("id") is None and not relation:
                anonymous_relations.append(relation)
            else:
                relations_by_key.setdefault(key, relation)

    return {
        "nodes": [*nodes_by_key.values(), *anonymous_nodes],
        "relations": [*relations_by_key.values(), *anonymous_relations],
    }


def extract_graph_from_context(ctx: Any) -> dict[str, list[dict[str, Any]]]:
    """Extract the fused graph from RetriCo PipeContext."""
    fusion_result = _context_get(ctx, "fusion_result")

    if fusion_result is not None:
        return _extract_subgraph(fusion_result)

    fallback_results = []
    for key in (
        "entity_embedding_retriever_result",
        "community_retriever_result",
    ):
        result = _context_get(ctx, key)
        if result is not None:
            fallback_results.append(_extract_subgraph(result))

    if fallback_results:
        logger.warning(
            "PipeContext has no fusion_result; merging available retrieval results."
        )
        return _merge_graphs(fallback_results)

    keys = getattr(ctx, "keys", None)
    available_keys = list(keys()) if callable(keys) else "unknown"
    logger.warning(
        "No graph result found in PipeContext. Available keys: %s",
        available_keys,
    )
    return {"nodes": [], "relations": []}


def _resolve_graph_store(graph_store_cfg: Any) -> Any:
    """Convert a dictionary graph-store configuration to a RetriCo config."""
    if isinstance(graph_store_cfg, dict):
        graph_store_config = getattr(retrico, "GraphStoreConfig", None)
        if graph_store_config is None:
            raise RuntimeError(
                "settings.graph_store is a dict, but this RetriCo version "
                "does not expose GraphStoreConfig."
            )
        return graph_store_config(**graph_store_cfg)

    return graph_store_cfg


def _configure_search_stores(builder: Any, graph_config: Any) -> None:
    """Configure graph and vector stores on a RetriCo search builder."""
    graph_config = _resolve_graph_store(graph_config)

    # RetriCo versions may expose graph_store() or the newer store() method.
    graph_store_method = getattr(builder, "graph_store", None)
    store_method = getattr(builder, "store", None)

    if callable(graph_store_method):
        graph_store_method(graph_config)
    elif callable(store_method):
        store_method(graph_config)
    else:
        raise RuntimeError(
            "The RetriCo search builder exposes neither graph_store() nor store()."
        )

    vector_store_method = getattr(builder, "vector_store", None)
    if callable(vector_store_method):
        vector_store_method(retrico.GraphDBVectorConfig())


def _require_method(builder: Any, method_name: str) -> Any:
    """Return a builder method or raise a version-specific API error."""
    method = getattr(builder, method_name, None)
    if not callable(method):
        raise RuntimeError(
            f"This RetriCo version does not expose {method_name}(). "
            "Check the installed package version against the RetriCo retrieval API."
        )
    return method


class GraphService:
    """Search, schema-filter, and serialize COPTER graph results using RetriCo."""

    def __init__(self, repository: Any, settings: ExtractionSettings) -> None:
        self.repository = repository
        self.settings = settings
        self.entity_labels = tuple(settings.entity_labels or ())
        self.relation_labels = tuple(settings.relation_labels or ())
        self.graph_data: dict[str, list[dict[str, Any]]] = {
            "nodes": [],
            "relations": [],
        }
        self.atoms: set[str] = set()
        self._search_executor: Any = None

    def _get_graph_config(self) -> Any:
        """Resolve the graph-store configuration from the repository or settings."""
        graph_config = getattr(self.repository, "config", None)

        if graph_config is None:
            graph_config = getattr(self.settings, "graph_store", None)

        if graph_config is None:
            raise ValueError("Graph store configuration is missing.")

        return _resolve_graph_store(graph_config)

    def _get_search_executor(self) -> Any:
        """Build and cache the entity/community RRF search pipeline."""
        if self._search_executor is not None:
            return self._search_executor

        fused_search_class = getattr(retrico, "RetriCoFusedSearch", None)
        if not callable(fused_search_class):
            raise RuntimeError(
                "RetriCoFusedSearch is unavailable in the installed RetriCo package."
            )

        graph_config = self._get_graph_config()

        entity_search = retrico.RetriCoSearch(name="entity_embedding_search")
        _configure_search_stores(entity_search, graph_config)
        entity_search.query_parser(
            method="gliner",
            labels=list(self.entity_labels),
        )
        entity_search.entity_embedding_retriever(
            top_k=ENTITY_TOP_K,
            max_hops=ENTITY_MAX_HOPS,
            vector_index_name="entity_embeddings",
            embedding_method=EMBEDDING_METHOD,
            model_name=EMBEDDING_MODEL,
        )

        community_search = retrico.RetriCoSearch(name="community_search")
        _configure_search_stores(community_search, graph_config)
        community_search.community_retriever(
            top_k=COMMUNITY_TOP_K,
            max_hops=COMMUNITY_MAX_HOPS,
            vector_index_name="community_embeddings",
        )

        fused_search = fused_search_class(
            entity_search,
            community_search,
            strategy="rrf",
            top_k=FUSION_TOP_K,
        )

        self._search_executor = fused_search.build()
        return self._search_executor

    # async def search(self, query: str) -> dict[str, list[dict[str, Any]]]:
    #     """Run a fused natural-language graph search and return COPTER-compatible data."""
    #     if not query or not query.strip():
    #         self.graph_data = {"nodes": [], "relations": []}
    #         self.atoms = set()
    #         return {"nodes": [], "relations": []}

    #     try:
    #         executor = self._get_search_executor()
    #         ctx = await asyncio.to_thread(
    #             executor.run,
    #             {"query": query.strip()},
    #         )

    #         normalized = extract_graph_from_context(ctx)
    #         logger.info(
    #             "Retrieved graph: %d nodes, %d relations",
    #             len(normalized["nodes"]),
    #             len(normalized["relations"]),
    #         )

    #         filtered = filter_graph_to_copter_schema(
    #             normalized,
    #             self.entity_labels,
    #             self.relation_labels,
    #         )

    #         logger.info(
    #             "Graph after COPTER schema filtering: %d nodes, %d relations",
    #             len(filtered["nodes"]),
    #             len(filtered["relations"]),
    #         )

    #         self.graph_data = filtered
    #         self.atoms = graph_atom_values(filtered)
    #         return self.serialize(filtered)

    #     except Exception as exc:
    #         logger.exception("Graph search failed for query=%r", query)
    #         raise ValueError(f"Graph search failed: {exc}") from exc

    async def search(self, query: str) -> dict[str, list[dict[str, Any]]]:
        """Run a fused graph search without post-retrieval schema filtering."""
        if not query or not query.strip():
            self.graph_data = {"nodes": [], "relations": []}
            self.atoms = set()
            return {"facts": []}

        try:
            executor = self._get_search_executor()
            ctx = await asyncio.to_thread(
                executor.run,
                {"query": query.strip()},
            )

            # Normalize the result shape only; do not remove nodes or relations.
            normalized = extract_graph_from_context(ctx)

            # print(f'NODES:\n{normalized["nodes"]}')

            logger.info(
                "Retrieved graph: %d nodes, %d relations",
                len(normalized["nodes"]),
                len(normalized["relations"]),
            )

            self.graph_data = normalized
            self.atoms = graph_atom_values(normalized)

            return self.serialize(normalized)

        except Exception as exc:
            logger.exception("Graph search failed for query=%r", query)
            raise ValueError(f"Graph search failed: {exc}") from exc

    def serialize(self, search_result: Mapping[str, Any]) -> GraphResponse:
        # if isinstance(search_result.get("relations"), list):
        #     relations = search_result["relations"]
        # else:
        #     relations = normalize_graph_result(search_result)["relations"]
        relations = search_result["relations"]
        nodes = search_result["nodes"]

        facts: list[dict[str, Any]] = []

        for node in nodes:
            facts.append({node["entity_type"]: [node["label"]]})

        for rel in relations:
            pred = first_present(rel, ("relation_type", "predicate", "type", "label"))
            if not pred:
                continue

            normalized_pred = str(pred).strip().lower().replace(" ", "_")
            head = first_present(rel, ("head_text", "head", "source", "from"))
            tail = first_present(rel, ("tail_text", "tail", "target", "to"))

            if head is not None or tail is not None:
                args = [arg for arg in (head, tail) if arg is not None]
            elif isinstance(rel.get("args"), list):
                args = rel["args"]
            else:
                args = []

            facts.append({normalized_pred: args})

        return GraphResponse(facts=facts)

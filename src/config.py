"""Configuration data and parameters that are used by all other modules.

This module defines the settings for RST processing, LLM model configurations,
extraction limits, and API-specific settings used for graph and rule services.
"""

from dataclasses import dataclass
from typing import Sequence, TypedDict, Callable, Any, cast

import importlib

import os
import json
from pathlib import Path

import retrico
from retrico.store.graph.base import BaseGraphStore
from docutils import nodes
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

load_dotenv()


DEFAULT_BASE_URL: str = "https://router.huggingface.co/v1"
"""The default base URL for the OpenAI-compatible LLM endpoint."""

DEFAULT_MODEL: str = "google/gemma-3-27b-it:deepinfra"
"""The default model identifier used if no model is specified in environment variables."""

DOCS_DIR: Path = Path("./documents")
"""The default path to the directory containing source documents."""


@dataclass(frozen=True)
class RstSettings:
    """Configuration shared by the RST processing classes.

    Attributes:
        max_files_per_batch (int): Maximum number of files to process in a single batch.
        max_chars_per_batch (int): Maximum number of characters to process in a single batch.
        chunk_limit (int): Limit for the size of processed chunks.
        excluded_nodes (tuple[type[nodes.Node], ...]): Tuple of docutils node types to be ignored.
    """

    max_files_per_batch: int = 20
    max_chars_per_batch: int = 100_000
    chunk_limit: int = 12_000
    excluded_nodes: tuple[type[nodes.Node], ...] = (
        nodes.literal_block,
        nodes.doctest_block,
        nodes.raw,
        nodes.comment,
        nodes.system_message,
    )


@dataclass(frozen=True)
class ModelSettings:
    """Settings for LLM model connection and generation.

    Attributes:
        base_url (str): The API endpoint URL for the LLM.
        api_key (str): The authentication key for the LLM provider.
        model (str): The identifier of the model to be used.
        temperature (float): Sampling temperature for generation. Defaults to 0.1.
    """

    base_url: str
    api_key: str
    model: str
    temperature: float = 0.1


@dataclass(frozen=True)
class BatchLimits:
    """Limits for batch processing during data extraction.

    Attributes:
        max_files (int): Maximum number of files per batch. Defaults to 16.
        max_chars (int): Maximum number of characters per batch. Defaults to 500,000.
    """

    max_files: int = 16
    max_chars: int = 500_000


class Labels(TypedDict):
    """Vocabulary labels for extraction.

    Attributes:
        entity_labels (Sequence[str]): List of allowed entity labels.
        relation_labels (Sequence[str]): List of allowed relation labels.
        atoms (Sequence[str]): List of Prolog atoms.
    """

    entity_labels: Sequence[str]
    relation_labels: Sequence[str]
    atoms: Sequence[str]


@dataclass(frozen=True)
class ExtractionSettings:
    """Configuration for the knowledge graph extraction process.

    Attributes:
        model (ModelSettings): LLM settings used for extraction.
        builder_name (str): Name of the RetriCo builder.
        entity_labels (Sequence[str]): Sequence of valid entity types.
        relation_labels (Sequence[str]): Sequence of valid relation types.
        graph_store (retrico.BaseStoreConfig): Configuration for the graph database.
        limits (BatchLimits): Limits for the extraction batch processing.
        chunk_method (str): Method used for chunking documents (e.g., 'paragraph').
    """

    model: ModelSettings
    builder_name: str
    entity_labels: Sequence[str]
    relation_labels: Sequence[str]
    graph_store: retrico.BaseStoreConfig  # retrico.FalkorDBLiteConfig
    limits: BatchLimits = BatchLimits()
    chunk_method: str = "paragraph"


_labels: Labels = {"entity_labels": [], "relation_labels": [], "atoms": []}
with open(
    Path(os.environ["CONFIG_DIR"]) / "labels.json", encoding="utf-8"
) as labels_file:
    _labels = json.load(labels_file)

extraction_settings = ExtractionSettings(
    model=ModelSettings(
        base_url=os.getenv("OPENAI_API_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.getenv("OPENAI_API_KEY", "dummy"),
        model=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
    ),
    builder_name=os.getenv("RETRICO_BUILDER_NAME", "extracted_facts"),
    entity_labels=_labels["entity_labels"],
    relation_labels=_labels["relation_labels"],
    graph_store=retrico.FalkorDBLiteConfig(),
)
"""Configuration for the knowledge graph extraction process 
(object of `ExtractionSettings` class).
"""


def _load_factory(spec: str) -> Callable[[], Any]:
    """Load a zero-argument factory from 'package.module:callable'.

    Args:
        spec (str): A string in the format 'package.module:callable'.

    Returns:
        Callable[[], Any]: The callable factory function.

    Raises:
        ValueError: If the spec string is not in the correct format.
        TypeError: If the loaded attribute is not callable.
    """
    module_name, separator, attribute_name = spec.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError("Factory must be specified as 'package.module:callable'.")

    module = importlib.import_module(module_name)
    factory = getattr(module, attribute_name, None)

    if not callable(factory):
        raise TypeError(f"Configured factory is not callable: {spec}")

    return factory


@dataclass(frozen=True)
class APISettings:
    """Settings for the API services and their LLM/Graph dependencies.

    Attributes:
        rules_dir (Path): Directory containing the rule files.
        index_json (Path): Path to the rule index JSON file.
        model_name (str): Name of the LLM model to use for API requests.
        base_url (str): Base URL for the LLM API.
        temperature (float): Generation temperature. Defaults to 0.0.
    """

    rules_dir: Path
    index_json: Path
    model_name: str
    base_url: str
    temperature: float = 0.0

    @property
    def rulers_directory(self) -> Path:
        """Path to the rules directory.

        Returns:
            Path: The directory where rules are stored.
        """
        return self.rules_dir

    @property
    def rules_index(self) -> Path:
        """Path to the rule index file.

        Returns:
            Path: The path to index.json.
        """
        return self.index_json

    def create_llm(self) -> ChatOpenAI:
        """Creates and configures a ChatOpenAI instance.

        Returns:
            ChatOpenAI: A configured LLM client.

        Raises:
            RuntimeError: If the OPENAI_API_KEY environment variable is not set.
        """
        api_key = cast(SecretStr, os.getenv("OPENAI_API_KEY"))
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY to configure the API model.")

        return ChatOpenAI(
            base_url=self.base_url,
            api_key=api_key,
            model=self.model_name,
            temperature=self.temperature,
        )

    def create_graph_repository(self) -> BaseGraphStore:
        """Creates a graph repository based on extraction settings.

        Returns:
            BaseGraphStore: An initialized graph store instance.
        """
        return retrico.create_graph_store(extraction_settings.graph_store)


api_settings = APISettings(
    rules_dir=Path(os.getenv("rulers_directory", "data/rules")),
    index_json=Path(os.getenv("RULE_INDEX_JSON", "data/rules/index.json")),
    model_name=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
    base_url=os.getenv("OPENAI_API_BASE_URL", DEFAULT_BASE_URL),
)
"""Settings for the API services and their LLM/Graph dependencies 
(object of `APISettings` class).
"""


@dataclass(frozen=True)
class GraphSearchSettings:
    """Settings for RetriCo graph search, including index names and search limits.

    Attributes:
        ENTITY_VECTOR_INDEX (str): Index name for entity embeddings.
        COMMUNITY_VECTOR_INDEX (str): Index name for community embeddings.
        ENTITY_TOP_K (int): Number of top results for entity search.
        COMMUNITY_TOP_K (int): Number of top results for community search.
        FUSION_TOP_K (int): Number of top results after fusing entity and community search.
        ENTITY_MAX_HOPS (int): Maximum number of hops for entity traversal.
        COMMUNITY_MAX_HOPS (int): Maximum number of hops for community traversal.
        EMBEDDING_METHOD (str): The embedding technique to use.
        EMBEDDING_MODEL (str): The model name for generating embeddings.
    """

    ENTITY_VECTOR_INDEX = "entity_embeddings"
    COMMUNITY_VECTOR_INDEX = "community_embeddings"

    ENTITY_TOP_K = 10
    COMMUNITY_TOP_K = 5
    FUSION_TOP_K = 20
    ENTITY_MAX_HOPS = 2
    COMMUNITY_MAX_HOPS = 2

    EMBEDDING_METHOD = "sentence_transformer"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

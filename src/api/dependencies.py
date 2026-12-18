"""
Dependency injection module for the API services.
Provides singletons and lifecycle management for Graph, Rule, and Prolog services.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import logging
from pathlib import Path
import json

from fastapi import FastAPI, HTTPException, Request
from langchain_openai import ChatOpenAI
from retrico.store.graph.base import BaseGraphStore

from .services import (
    GraphService,
    PrologService,
    RuleService,
)

from ..config import api_settings, extraction_settings, GraphSearchSettings

logger = logging.getLogger(__name__)

INDEX_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "rules" / "index.json"
)


@dataclass
class Services:
    """
    Container for application services.
    Provides access to core business logic components.
    """

    graph: GraphService
    rules: RuleService
    prolog: PrologService

    # Retain these so application shutdown can close infrastructure resources
    # when their implementations provide close() or aclose().
    llm: ChatOpenAI
    graph_repository: BaseGraphStore


def create_services() -> Services:
    """Initializes all required services for the application.
    Returns a Services container.

    Returns:
        Services: A set of initialized services and dependencies.
    """
    llm = api_settings.create_llm()
    graph_repository = api_settings.create_graph_repository()

    graph = GraphService(
        extraction_settings.graph_store, extraction_settings, GraphSearchSettings()
    )

    rules = RuleService(
        rules_dir=api_settings.rulers_directory,
        index_path=api_settings.rules_index,
        top_k=3,
    )

    # Initialize PrologService here instead of using a global singleton
    rule_index = _load_rule_index()
    provenance_index = _load_provenance_index(INDEX_PATH)

    try:
        prolog = PrologService(
            rule_index=rule_index,
            entity_labels=list(extraction_settings.entity_labels),
            relation_labels=list(extraction_settings.relation_labels),
            provenance_index=provenance_index,
        )
    except Exception as e:
        logger.error("Critical: Failed to initialize Prolog Engine: %s", e)
        raise RuntimeError(f"Prolog Engine Initialization Failed: {e}") from e

    return Services(
        graph=graph,
        rules=rules,
        prolog=prolog,
        llm=llm,
        graph_repository=graph_repository,
    )


def initialize_services(app: FastAPI) -> None:
    """Create one services set per application process.

    Args:
        app (FastAPI): Instance of FastAPI app.
    """
    app.state.services = create_services()


async def close_services(app: FastAPI) -> None:
    """Close infrastructure resources when they expose a close method.

    Args:
        app (FastAPI): Instance of FastAPI app.
    """
    services: Services | None = getattr(app.state, "services", None)
    if services is None:
        return

    seen: set[int] = set()

    for resource in (services.llm, services.graph_repository):
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))

        close = getattr(resource, "aclose", None)
        if close is None:
            close = getattr(resource, "close", None)
        if not callable(close):
            continue

        result = close()
        if inspect.isawaitable(result):
            await result

    del app.state.services


def _get_services(request: Request) -> Services:
    """Internal helper to retrieve services from the request state.

    Args:
        request (Request): An HTTP FastAPI request.

    Returns:
        Services: A set of initialized services and dependencies.
    """
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(
            status_code=503,
            detail="Application services are not initialized.",
        )
    return services


def get_graph_service(request: Request) -> GraphService:
    """FastAPI dependency provider for the GraphService.

    Args:
        request (Request): An HTTP FastAPI request.

    Returns:
        GraphService: The graph search service.
    """
    return _get_services(request).graph


def get_rule_service(request: Request) -> RuleService:
    """FastAPI dependency provider for the RuleService.

    Args:
        request (Request): An HTTP FastAPI request.

    Returns:
        RuleService: The rules search and retrieval service.
    """
    return _get_services(request).rules


def get_prolog_service(request: Request) -> PrologService:
    """FastAPI dependency provider for the PrologService.

    Args:
        request (Request): An HTTP FastAPI request.

    Returns:
        PrologService: The reasoning and Prolog execution service.
    """
    return _get_services(request).prolog


def _load_rule_index() -> dict[str, str]:
    """
    Reads the index.json and creates a mapping from
    rule_set_id (stem) to absolute prolog_path.

    Returns:
        dict[str, str]: A mapping from rules set id to filepath to this set.
    """
    mapping: dict[str, str] = {}
    if not INDEX_PATH.exists():
        logger.error("Rule index not found at %s", INDEX_PATH)
        return mapping

    try:
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            for entry in data:
                full_path = entry.get("prolog_path")
                if full_path:
                    p = Path(full_path)
                    # Only store the stem (e.g., 'radio-failsafe')
                    mapping[p.stem] = str(p)

        logger.info("Loaded %d rule sets from index.", len(mapping))
    except (json.JSONDecodeError, OSError) as e:
        logger.error("Failed to load rule index: %s", e)

    return mapping


def _load_provenance_index(index_path: Path) -> dict[str, str]:
    """
    Loads provenance mapping for rules.
    Returns a dictionary mapping rule IDs to provenance file paths.

    Returns:
        dict[str, str]: A mapping from rules set id to provenance file paths.
    """
    if not index_path.exists():
        logger.warning("Rule index not found at %s", index_path)
        return {}

    try:
        with index_path.open(encoding="utf-8") as f:
            entries = json.load(f)

        mapping: dict[str, str] = {}
        for entry in entries:
            rule_path = entry.get("prolog_path")
            provenance_path = entry.get("provenance_path")
            if not rule_path or not provenance_path:
                continue

            rule_id = Path(rule_path).stem
            path = Path(provenance_path)
            if not path.is_absolute():
                path = index_path.parent / path
            mapping[rule_id] = str(path.resolve())

        return mapping
    except (json.JSONDecodeError, OSError):
        logger.exception("Failed to load provenance index")
        return {}

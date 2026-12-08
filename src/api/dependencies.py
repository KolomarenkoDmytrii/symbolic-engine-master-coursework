from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any
import logging
from pathlib import Path
import json

from fastapi import HTTPException, Request
import retrico

from .services import (
    AnswerService,
    ChatService,
    FactService,
    GraphService,
    PipelineService,
    PlanningService,
    PrologService,
    RuleService,
)

from ..config import api_settings, extraction_settings

logger = logging.getLogger(__name__)

# Global cache for the singleton and the rule index
_prolog_service_instance: PrologService | None = None
_rule_index_cache: Dict[str, str] = {}

INDEX_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "rules" / "index.json"
)


@dataclass
class Services:
    graph: GraphService
    rules: RuleService
    facts: FactService
    planning: PlanningService
    prolog: PrologService
    answer: AnswerService
    pipeline: PipelineService
    chat: ChatService

    # Retain these so application shutdown can close infrastructure resources
    # when their implementations provide close() or aclose().
    llm: Any
    graph_repository: Any


def create_services() -> Services:
    llm = api_settings.create_llm()
    graph_repository = api_settings.create_graph_repository()

    graph = GraphService(graph_repository, extraction_settings)

    rules = RuleService(
        rules_dir=api_settings.rulers_directory,
        index_path=api_settings.rules_index,
        top_k=3,
    )

    facts = FactService(llm)
    planning = PlanningService(llm)
    # prolog = PrologService(timeout_seconds=20)
    prolog = get_prolog_service()
    answer = AnswerService(llm)

    pipeline = PipelineService(
        graph_service=graph,
        rule_service=rules,
        fact_service=facts,
    )

    chat = ChatService(
        pipeline_service=pipeline,
        planning_service=planning,
        prolog_service=prolog,
        answer_service=answer,
    )

    return Services(
        graph=graph,
        rules=rules,
        facts=facts,
        planning=planning,
        prolog=prolog,
        answer=answer,
        pipeline=pipeline,
        chat=chat,
        llm=llm,
        graph_repository=graph_repository,
    )


def initialize_services(app: Any) -> None:
    """Create one service graph per application process."""
    app.state.services = create_services()


async def close_services(app: Any) -> None:
    """Close infrastructure resources when they expose a close method."""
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
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(
            status_code=503,
            detail="Application services are not initialized.",
        )
    return services


def get_chat_service(request: Request) -> ChatService:
    return _get_services(request).chat


def get_graph_service(request: Request) -> GraphService:
    return _get_services(request).graph


def get_rule_service(request: Request) -> RuleService:
    return _get_services(request).rules


# def _load_rule_index() -> dict[str, str]:
#     """
#     Reads the index.json and creates a mapping from
#     rule_set_id (slug) to absolute prolog_path.
#     """
#     mapping = {}
#     if not INDEX_PATH.exists():
#         logger.error(f"Rule index not found at {INDEX_PATH}")
#         return mapping

#     try:
#         with open(INDEX_PATH, "r") as f:
#             data = json.load(f)
#             for entry in data:
#                 # The rule_set_id is the filename without extension
#                 # (e.g., 'deadreckoning-failsafe' from 'deadreckoning-failsafe.pl')
#                 # We extract it from the prolog_path to be precise.
#                 full_path = entry.get("prolog_path")
#                 if full_path:
#                     p = Path(full_path)
#                     rule_id = p.stem  # e.g., 'deadreckoning-failsafe'
#                     mapping[rule_id] = str(p)

#                     # ADDED: Also map the .rst version to support clients
#                     # that use the original source extension in their requests.
#                     mapping[f"{rule_id}.rst"] = str(p)

#         logger.info(f"Loaded {len(mapping)} rule sets from index.")
#     except Exception as e:
#         logger.error(f"Failed to load rule index: {e}")


#     return mapping
def _load_rule_index() -> dict[str, str]:
    """
    Reads the index.json and creates a mapping from
    rule_set_id (stem) to absolute prolog_path.
    """
    mapping = {}
    if not INDEX_PATH.exists():
        logger.error(f"Rule index not found at {INDEX_PATH}")
        return mapping

    try:
        with open(INDEX_PATH, "r") as f:
            data = json.load(f)
            for entry in data:
                full_path = entry.get("prolog_path")
                if full_path:
                    p = Path(full_path)
                    # Only store the stem (e.g., 'radio-failsafe')
                    # This creates a clean, single source of truth for IDs
                    mapping[p.stem] = str(p)

        logger.info(f"Loaded {len(mapping)} rule sets from index.")
    except Exception as e:
        logger.error(f"Failed to load rule index: {e}")

    return mapping

def _load_provenance_index(index_path: Path) -> dict[str, str]:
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
    except Exception:
        logger.exception("Failed to load provenance index")
        return {}


def get_prolog_service() -> PrologService:
    """
    Dependency provider for the PrologService.
    Uses a singleton pattern and pre-loads the rule index for fast lookups.
    """
    global _prolog_service_instance, _rule_index_cache

    # 1. Load index if not already loaded
    if not _rule_index_cache:
        _rule_index_cache = _load_rule_index()

    # 2. Initialize service singleton if not already initialized
    if _prolog_service_instance is None:
        try:
            # We pass the index cache to the service so it can resolve paths
            _prolog_service_instance = PrologService(
                rule_index=_rule_index_cache,
                entity_labels=extraction_settings.entity_labels,
                relation_labels=extraction_settings.relation_labels,
                provenance_index=_load_provenance_index(INDEX_PATH),
            )
        except Exception as e:
            logger.error(f"Critical: Failed to initialize Prolog Engine: {e}")
            raise RuntimeError(f"Prolog Engine Initialization Failed: {e}")

    return _prolog_service_instance

"""Endpoints for Knowledge Graph operations, including querying and extraction."""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import get_graph_service
from ..schemas import (
    GraphExtractionResponse,
    GraphResponse,
    GraphSearchRequest,
)
from ..services.graph_service import GraphService
from ...config import DOCS_DIR, extraction_settings
from ...facts_extraction.extraction import extract_facts

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/graph",
    tags=["Knowledge Graph"],
)


async def _call_maybe_async(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a callable that may return either a synchronous value or an awaitable."""
    result = func(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _run_graph_extraction() -> None:
    """Trigger knowledge graph extraction from DOCS_DIR."""
    output_dir = Path("./output")

    # Synchronous `extract_facts` is launched in a separate thread so as
    # not to block the FastAPI event loop.
    await asyncio.to_thread(
        extract_facts,
        docs_root=DOCS_DIR,
        settings=extraction_settings,
        output_dir=output_dir,
    )


@router.post(
    "/query",
    response_model=GraphResponse,
    summary="Search knowledge graph",
    responses={
        422: {"description": "Malformed query request."},
        500: {"description": "Internal error during graph query."},
    },
)
async def query_graph_endpoint(
    request: GraphSearchRequest,
    service: GraphService = Depends(get_graph_service),
) -> GraphResponse:
    """Searches the knowledge graph and returns matching facts.

    Args:
        request (GraphSearchRequest): Search request containing the natural-language query.
        service (GraphService): Graph service injected by FastAPI.

    Returns:
        Serialized graph facts.

    Raises:
        HTTPException: With status 422 for a `ValueError`, or 500 for another
            unexpected error.
    """
    try:
        result = await service.search(request.query)
        return result
    except ValueError as exc:
        # This handles logic errors (e.g. malformed query) as 400/422
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail="An internal error occurred during graph query."
        ) from exc


@router.post(
    "/extract",
    response_model=GraphExtractionResponse,
    summary="Extract knowledge graph",
    responses={
        404: {"description": "Documentation directory not found."},
        422: {"description": "Invalid extraction parameters."},
        500: {"description": "Knowledge graph extraction failed."},
    },
)
async def extract_graph_endpoint() -> GraphExtractionResponse:
    """
    Triggers the process of extracting a knowledge graph from the documentation directory.

    Returns:
        GraphExtractionResponse indicating if the process was successful.
    """
    logger.info(
        "Starting knowledge graph extraction task from DOCS_DIR='%s'.", DOCS_DIR
    )

    try:
        await _run_graph_extraction()
        return GraphExtractionResponse(processed=True)

    # pylint: disable=duplicate-code
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Knowledge graph extraction failed.",
        ) from exc
    # pylint: enable=duplicate-code

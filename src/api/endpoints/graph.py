from __future__ import annotations

import asyncio
import inspect
import traceback
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

# from .. import config as app_config
from ..dependencies import get_graph_service
from ..schemas import (
    GraphExtractionRequest,
    GraphExtractionResponse,
    GraphResponse,
    GraphSearchRequest,
)
from ..services.graph_service import GraphService
from ...config import DOCS_DIR, RstSettings, extraction_settings
from ...facts_extraction.extraction import extract_facts
from ...docs.text_extraction import RstTextExtractor

router = APIRouter(
    prefix="/graph",
    tags=["Knowledge Graph"],
)


# def _resolve_docs_dir() -> Path:
#     """Resolve DOCS_DIR from src.config with a safe fallback to ./docs."""
#     configured_dir = getattr(app_config, "DOCS_DIR", None)
#     if configured_dir is None:
#         rst_settings = getattr(app_config, "rst_settings", None)
#         configured_dir = getattr(rst_settings, "docs_dir", Path("./docs"))
#     return Path(configured_dir)


async def _call_maybe_async(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a callable that may return either a synchronous value or an awaitable."""
    result = func(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _run_graph_extraction(
    service: GraphService,
    docs_dir: Path,
) -> list[str]:
    """Trigger knowledge graph extraction from DOCS_DIR."""
    rst_settings = RstSettings()
    output_dir = Path("./output")

    # Запускаємо синхронну extract_facts у окремому потоці, щоб не блокувати FastAPI event loop
    merged_path = await asyncio.to_thread(
        extract_facts,
        docs_root=docs_dir,
        settings=extraction_settings,
        rst_settings=rst_settings,
        output_dir=output_dir,
    )

    # Повертаємо список оброблених файлів (або шлях до результату) для GraphExtractionResponse
    parts_dir = output_dir / "parts"
    if parts_dir.exists():
        return [
            p.stem.replace("__", "/") + ".rst" for p in sorted(parts_dir.glob("*.json"))
        ]
    return [str(merged_path)]


@router.post("/query", response_model=GraphResponse)
async def query_graph_endpoint(
    request: GraphSearchRequest,
    service: GraphService = Depends(get_graph_service),
) -> GraphResponse:
    try:
        # 1. Perform the search
        # raw_result = await service.search(request.query)
        result = await service.search(request.query)

        # 2. Standardize the output to match GraphResponse schema
        # This is crucial to avoid the 500 error caused by FastAPI validation
        # standardized_result = service.serialize(raw_result)

        # return standardized_result
        return result

    except ValueError as exc:
        # This handles logic errors (e.g. malformed query) as 400/422
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        # This ensures we log the actual error before sending a generic 500
        import traceback

        print(f"CRITICAL ERROR in /graph/query: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500, detail="An internal error occurred during graph query."
        )


@router.post("/extract", response_model=GraphExtractionResponse)
async def extract_graph_endpoint(
    service: GraphService = Depends(get_graph_service),
) -> GraphExtractionResponse:
    # docs_dir = _resolve_docs_dir()
    docs_dir = DOCS_DIR
    print(
        f"[GRAPH_EXTRACTION] Starting knowledge graph extraction task from DOCS_DIR={docs_dir}.",
        flush=True,
    )

    try:
        processed_files = await _run_graph_extraction(
            service=service,
            docs_dir=docs_dir,
        )
        # atoms = sorted(service.get_atoms(graph_data))

        # return GraphExtractionResponse.model_validate(
        #     {
        #         "nodes": graph_data.get("nodes", []),
        #         "relations": graph_data.get("relations", []),
        #         "atoms": atoms,
        #     }
        # )
        return {"processed_files": processed_files}

    except LookupError as exc:
        traceback.print_exc()
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except ValueError as exc:
        traceback.print_exc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except HTTPException:
        traceback.print_exc()
        raise

    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail="Knowledge graph extraction failed.",
        ) from exc

"""Endpoints for managing and extracting Prolog rules."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import get_rule_service
from ..schemas import (
    RuleExtractionResponse,
    RuleSelectionRequest,
    RuleSelectionResponse,
    SelectedRule,
)
from ..services.rules.signatures import RuleSignature
from ..services.rule_service import RuleService
from ...rules_extraction.models import FileProcessResult
from ...config import DOCS_DIR

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/rules",
    tags=["Rules Management"],
)


async def _run_rule_extraction(
    service: RuleService,
) -> tuple[list[FileProcessResult], list[RuleSignature]]:
    """
    Delegation of responsibility to the Service layer.
    The RuleService handles the orchestration, loop, and standardization.

    Args:
        service (RuleService): A rules retrieval service instance.

    Returns:
        tuple[list[FileProcessResult], list[RuleSignature]]:
            A tuple containing the list of file process results and
            the merged signatures.
    """
    return await service.run_extraction_pipeline(DOCS_DIR)


@router.post(
    "/select",
    response_model=RuleSelectionResponse,
    summary="Select applicable rules",
    responses={
        404: {"description": "No matching rules or index missing."},
        422: {"description": "Invalid input format."},
        500: {"description": "Unexpected error during rule selection."},
    },
)
def select_rules_endpoint(
    payload: RuleSelectionRequest,
    service: RuleService = Depends(get_rule_service),
) -> RuleSelectionResponse:
    """
    Selects applicable rules based on a natural language question.

    Args:
        payload (RuleSelectionRequest): Request containing the user question.
        service (RuleService): Rule service injected by FastAPI.

    Returns:
        RuleSelectionResponse containing selected rules and signatures.
    """
    try:
        artifacts, signatures = service.select_rules(payload.question)

        return RuleSelectionResponse(
            selected_rules=[
                SelectedRule(artifact_id=a.artifact_id, domain=a.domain)
                for a in artifacts
            ],
            signatures=signatures,
        )

    except LookupError as exc:
        # This is a legitimate "no results" case
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except FileNotFoundError as exc:
        # This happens if the index itself is missing
        raise HTTPException(
            status_code=404, detail=f"Resource not found: {str(exc)}"
        ) from exc

    except ValueError as exc:
        # This happens if the input or JSON format is invalid
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during rule selection.",
        ) from exc


@router.post(
    "/extract",
    response_model=RuleExtractionResponse,
    summary="Extract Prolog rules",
    responses={
        404: {"description": "Documentation directory not found."},
        422: {"description": "Invalid extraction parameters."},
        500: {"description": "Prolog rule extraction failed."},
    },
)
async def extract_rules_endpoint(
    service: RuleService = Depends(get_rule_service),
) -> RuleExtractionResponse:
    """
    Extracts Prolog rules from the documentation directory.

    Args:
        service (RuleService): Rule service injected by FastAPI.

    Returns:
        RuleExtractionResponse containing extracted rules and signatures.
    """
    logger.info("Starting Prolog rules extraction task from DOCS_DIR='%s'.", DOCS_DIR)

    try:
        # The service handles the heavy lifting of iterating through files and building chains
        extracted_rules, signatures = await _run_rule_extraction(service)

        return RuleExtractionResponse(
            extracted_rules=extracted_rules,
            signatures=signatures,
        )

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
            detail=f"Prolog rule extraction failed: {str(exc)}",
        ) from exc
    # pylint: enable=duplicate-code

"""Reasoning endpoints processing."""

from fastapi import APIRouter, Depends
from src.api.dependencies import get_prolog_service
from src.api.services.prolog_service import PrologService
from ..schemas import ReasoningRequest, ProofResponse

router = APIRouter()


@router.post("/query", response_model=ProofResponse, summary="Execute reasoning query")
async def run_query(
    request: ReasoningRequest,
    service: PrologService = Depends(get_prolog_service),  # Injected singleton
) -> ProofResponse:
    """
    Executes a reasoning query using the Prolog service.

    Args:
        request (ReasoningRequest): The request containing the query details.
        service (PrologService): The injected Prolog service instance.

    Returns:
        ProofResponse: The result of the reasoning execution.
    """
    return service.execute_reasoning(request)

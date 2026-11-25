from fastapi import APIRouter, Depends
from src.api.dependencies import get_prolog_service
from src.api.services.prolog_service import PrologService
from ..schemas import ReasoningRequest

router = APIRouter()


@router.post("/query")
async def run_query(
    request: ReasoningRequest,
    service: PrologService = Depends(get_prolog_service),  # Injected singleton
):
    return service.execute_reasoning(request)

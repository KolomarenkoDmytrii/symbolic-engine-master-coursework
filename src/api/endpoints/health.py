"""Health check endpoint to verify that all core services are initialized."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from ..dependencies import _get_services
from ..schemas import HealthResponse, UnhealthyHealthResponse, ServiceStatuses

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        503: {
            "model": UnhealthyHealthResponse,
            "description": "One or more core services are unavailable.",
        }
    },
)
async def health(request: Request) -> HealthResponse | JSONResponse:
    """
    Health check to verify that all core services are initialized.

    Args:
        request (Request): An HTTP FastAPI request.

    Returns:
        HealthResponse | JSONResponse:
            `HealthResponse` if no errors are thrown during a check or `JSONResponse`
            that corresponds to `UnhealthyHealthResponse` if any errors are thrown
            with description.
    """
    try:
        services = _get_services(request)
        return HealthResponse(
            status="ok",
            services=ServiceStatuses(
                graph="initialized" if services.graph else "missing",
                rules="initialized" if services.rules else "missing",
                query="initialized" if services.prolog else "missing",
            ),
        )
    except Exception:  # pylint: disable=broad-exception-caught
        # Log the exception server-side; avoid exposing internal details publicly.
        return JSONResponse(
            status_code=503,
            content=UnhealthyHealthResponse(
                status="unhealthy",
                detail="A core service is unavailable.",
            ).model_dump(),
        )

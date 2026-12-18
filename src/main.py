"""The application entrypoint. Start the app with
`uvicorn src.main:app --host 0.0.0.0 --port 8000`.
"""

from collections.abc import AsyncIterator

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from gliner import GLiNER # type: ignore[import-untyped]

from .api.endpoints.execution import router as execution_router
from .api.endpoints.graph import router as graph_router
from .api.endpoints.rules import router as rules_router
from .api.endpoints.health import router as health_router
from .api.dependencies import close_services, initialize_services

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Initialize dependencies of the app."""
    fastapi_app.state.gliner = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")
    initialize_services(fastapi_app)

    try:
        yield
    finally:
        await close_services(fastapi_app)
        app.state.gliner = None


app = FastAPI(
    title="Copter Reasoning API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(execution_router, prefix="/api/v1")
app.include_router(graph_router, prefix="/api/v1")
app.include_router(rules_router, prefix="/api/v1")
app.include_router(health_router, prefix="/api/v1")

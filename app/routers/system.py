#Endpoints not concerned by doc processing

from fastapi import APIRouter, Response
from sqlalchemy import text

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import state #loading dependencies
from app.schemas import HealthChecks, HealthResponse
from src.common.database import engine

router = APIRouter(tags=["system"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description=(
        "Checks runtime health of every dependency. `database` is a **live** `SELECT 1`; "
        "models are checked via `is not None` (they don't crash after loading).\n\n"
        "**Status logic**:\n"
        "- `healthy` → all components OK\n"
        "- `degraded` → DB responds but a model is missing\n"
        "- `unhealthy` → DB unreachable\n\n"
        "Used by Cloud Run for readiness probes."
    ),
)
def health() -> HealthResponse:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    checks = HealthChecks(
        database=db_ok,
        retriever=state.retriever is not None,
        parser=state.parser_router is not None,
        classifier=state.classifier is not None,
        ingestor=state.ingestor is not None,        # ← ajouté
        indexer=state.indexer is not None,          # ← ajouté
    )

    if all([db_ok, checks.retriever, checks.parser, checks.classifier, checks.ingestor, checks.indexer]):
        status = "healthy"
    elif db_ok:
        status = "degraded" # Database ok but another tool down
    else:
        status = "unhealthy"

    return HealthResponse(status=status, checks=checks)

@router.get("/metrics", include_in_schema=True)
def metrics() -> Response:
    """Expose Prometheus metrics in text exposition format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
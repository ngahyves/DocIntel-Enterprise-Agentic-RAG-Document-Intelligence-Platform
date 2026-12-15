import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse 

#Rate limiting
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app import state # Heavy dependencies (database, parser, classifier, retriever)
from app.metrics import REQUEST_COUNT, REQUEST_LATENCY 
from app.routers import documents, rag, system #system endpoints(health & prometheus)
#Agents
from app.routers import agents, documents, rag, system

from src.common.logger import Logger
log = Logger(__name__)


#Rate limiting
def _rate_limit_key(request: Request) -> str:
    """Rate limit by API key if present, otherwise by client IP."""
    return request.headers.get("X-API-Key") or get_remote_address(request)

limiter = Limiter(key_func=_rate_limit_key, default_limits=["100/minute"]) #100 RPM by endpoint, by key

@asynccontextmanager
async def lifespan(app: FastAPI):
    state.init()
    yield

# Description
app = FastAPI(
    title="Doc Intel API",
    version="1.0.0",
    description=(
        "## Intelligent Document Processing API\n\n"
        "Ingest heterogeneous documents (PDF, Excel, JSON, images, emails), classify them, "
        "and query them through a RAG pipeline with cited answers.\n\n"
        "### Pipeline\n"
        "1. **Ingest** — `POST /documents` parses, classifies, chunks, and embeds a file.\n"
        "2. **Query** — `POST /answer` retrieves relevant chunks and generates a cited answer.\n"
        "3. **Inspect** — `POST /search` returns raw chunks (no LLM) for debugging."
    ),
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ─── Exception handler ──
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log.error(f"Unhandled on {request.method} {request.url.path}: {type(exc).__name__}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start

    route = request.scope.get("route")
    endpoint = route.path if route else request.url.path

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status_code=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(elapsed)
    return response


app.include_router(system.router)
app.include_router(documents.router)
app.include_router(rag.router)
app.include_router(agents.router)



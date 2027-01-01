import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError

from backend.app.core.config import settings
from backend.app.db.session import ensure_indexes, get_client
from backend.app.api.endpoints import auth, documents, nlp, research

logger = logging.getLogger(__name__)


def _prepare_database():
    try:
        ensure_indexes()
    except PyMongoError as exc:
        logger.error("MongoDB is unreachable, will retry on the next request: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # In the background: a slow or paused database must not stop the server from starting.
    threading.Thread(target=_prepare_database, daemon=True).start()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
if settings.BACKEND_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(o) for o in settings.BACKEND_CORS_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(auth.router,      prefix=f"{settings.API_V1_STR}/auth",      tags=["auth"])
app.include_router(documents.router, prefix=f"{settings.API_V1_STR}/documents", tags=["documents"])
app.include_router(nlp.router,       prefix=f"{settings.API_V1_STR}/nlp",       tags=["nlp"])
app.include_router(research.router,  prefix=f"{settings.API_V1_STR}/research",  tags=["research"])


# ── Errors and health ─────────────────────────────────────────────────────────
@app.exception_handler(PyMongoError)
def database_unavailable(_request, exc):
    logger.error("Database error: %s", exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The database is temporarily unavailable. Please try again shortly."},
    )


@app.get("/health")
def health():
    """503 when the database is down, so uptime monitors notice."""
    try:
        get_client().admin.command("ping")
    except PyMongoError as exc:
        logger.error("Health check failed: %s", exc)
        return JSONResponse(status_code=503, content={"status": "degraded", "database": "unreachable"})
    return {"status": "ok", "database": "ok"}


@app.get("/")
def read_root():
    return {"status": "ok", "project": settings.PROJECT_NAME}

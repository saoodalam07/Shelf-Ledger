from fastapi import APIRouter
from fastapi.responses import JSONResponse

from shelfledger.api.common import ServicesDep

router = APIRouter(tags=["health"])


@router.get("/healthz")
def alive() -> dict:
    """The process is up. Says nothing about the database."""
    return {"status": "ok"}


@router.get("/readyz")
def ready(services: ServicesDep):
    """The database answers. A failure shows no detail."""
    try:
        with services.connect() as conn:
            conn.execute("SELECT 1")
    except Exception:
        return JSONResponse({"status": "unavailable"}, status_code=503)
    return {"status": "ok"}

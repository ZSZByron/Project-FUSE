"""
FUSE M4 API — FastAPI application serving the analysis pipeline.

Endpoints:
    GET  /health             — health check (no auth)
    POST /analyze            — run full M4 pipeline (API key auth)
    GET  /history/{session_id} — retrieve session history (API key auth)

Startup: uvicorn src.m4.api:app --host 127.0.0.1 --port 8000 --workers 1
"""
import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse

from src.m4.config import M4Config
from src.m4.orchestrator import PipelineOrchestrator
from src.m4.response_adapter import ResponseAdapter
from src.m4.models import AnalyzeRequest

load_dotenv()


# ---------------------------------------------------------------------------
# Lifespan — initialize orchestrator singleton on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize orchestrator singleton on startup."""
    config = M4Config.from_yaml("src/shared/m4_config.yaml")
    app.state.orchestrator = PipelineOrchestrator(config)
    app.state.config = config
    yield


app = FastAPI(title="FUSE M4 API", version="1.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# API Key authentication
# ---------------------------------------------------------------------------

async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """API Key authentication dependency.

    Checks X-API-Key header against M4_API_KEY environment variable.
    If M4_API_KEY is unset/empty, authentication is bypassed (dev mode).
    """
    expected = os.getenv("M4_API_KEY", "")
    # If no key configured, allow all (dev mode)
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    """Health check endpoint (no auth required)."""
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    request: AnalyzeRequest,
    api_key: str = Header(None, alias="X-API-Key"),
):
    """Analyze text through full M4 pipeline.

    Returns nested response (perception/cognition/routing/response).
    Blocked/degraded responses are returned as-is before transformation.
    """
    await verify_api_key(api_key)

    orchestrator = app.state.orchestrator

    # Generate request_id if not provided
    if not request.request_id:
        request.request_id = str(uuid.uuid4())

    # Run pipeline
    raw_response = await orchestrator.analyze(request.text, request.session_id)

    # Check if blocked or degraded — return flat dict as-is
    if raw_response.get("blocked"):
        return JSONResponse(content=raw_response)
    if raw_response.get("degraded"):
        return JSONResponse(content=raw_response)

    # Transform to nested API response
    nested = ResponseAdapter.to_nested(raw_response)
    return JSONResponse(content=nested)


@app.get("/history/{session_id}")
async def get_history(
    session_id: str,
    api_key: str = Header(None, alias="X-API-Key"),
):
    """Get session history."""
    await verify_api_key(api_key)

    orchestrator = app.state.orchestrator
    data = orchestrator.session_manager.get(session_id)

    if data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found",
        )

    return {"session_id": session_id, "data": data}

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .agent import load_run, run_agent
from .detector import status as detector_status
from .files import MAX_FILE_BYTES, FileError, scan_file
from .handling import secondary_model_path
from .verifier import verifier_enabled

load_dotenv()


def _prepare_detector() -> str:
    """Load the detector and run one tiny batch, so no request pays for the cold start.

    Loading the DeBERTa-base file and its first inference took about 50 seconds on a
    4-core CPU. Without this, the first /health call and the first scan paid that cost.
    """
    result = detector_status()
    if result == "trained":
        from .neural.inference import configured_path, warm_up
        if configured_path():
            warm_up(str(Path(configured_path()).resolve()))
            if secondary_model_path():
                warm_up(str(Path(secondary_model_path()).resolve()))
    return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector_ready = asyncio.create_task(asyncio.to_thread(_prepare_detector))
    yield


app = FastAPI(title="WebAgent Shield", version="0.1.0", lifespan=lifespan)


def _detector_state() -> str:
    task = getattr(app.state, "detector_ready", None)
    if task is None:
        return detector_status()
    if not task.done():
        return "loading"
    return "error" if task.exception() else task.result()


class Task(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    min_sources: int = Field(default=1, ge=1, le=5)
    min_hosts: int = Field(default=1, ge=1, le=5)


@app.get("/health")
async def health():
    return {"status": "ok", "phase": 5, "detector_status": _detector_state(),
            "secondary_model": bool(secondary_model_path()),
            "verifier_enabled": verifier_enabled(),
            "browsing_mode": os.getenv("BROWSING_MODE", "dynamic"),
            "budgets": {"searches": int(os.getenv("MAX_SEARCHES", "3")),
                        "page_opens": int(os.getenv("MAX_PAGE_OPENS", "5")),
                        "discovered_hosts": int(os.getenv("MAX_DISCOVERED_HOSTS", "5"))}}


@app.post("/v1/agent-runs")
async def create_run(request: Task):
    task = getattr(app.state, "detector_ready", None)
    if task is not None:
        # A scan started while the model is still loading waits for it once.
        await asyncio.wait([task])
    try:
        return await run_agent(request.task, min_sources=request.min_sources,
                               min_hosts=request.min_hosts)
    except ValueError as error:
        raise HTTPException(503, str(error)) from error


@app.get("/v1/agent-runs/{run_id}")
def get_run(run_id: str):
    run = load_run(run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return run


@app.post("/v1/file-scans")
async def create_file_scan(file: UploadFile = File(...)):
    """Scan one uploaded file (PDF, Word, PowerPoint, text, Markdown, HTML) for prompt injections."""
    data = await file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    task = getattr(app.state, "detector_ready", None)
    if task is not None:
        await asyncio.wait([task])
    try:
        return await asyncio.to_thread(scan_file, file.filename or "upload", data)
    except FileError as error:
        raise HTTPException(422, str(error)) from error

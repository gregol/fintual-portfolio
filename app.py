"""Fintual take-home: stateless FastAPI application."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO
from math import isfinite
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from portfolio.domain import DomainError, optimize, read_returns

MAX_REQUEST = 1_500_000
MAX_CSV = 1_400_000
ROOT = Path(__file__).resolve().parent
SOURCE_FILES = (
    "app.py", ".python-version", ".gitignore", ".dockerignore", ".vercelignore",
    "Dockerfile", "vercel.json", "requirements.txt", "requirements-dev.txt", "README.md",
    "portfolio/__init__.py", "portfolio/domain.py", "public/index.html", "public/sample.csv",
    "tests/test_portfolio.py",
)
HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
FORM_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {"multipart/form-data": {"schema": {
            "type": "object",
            "required": ["file", "risk_level", "max_weight"],
            "properties": {
                "file": {"type": "string", "format": "binary", "description": "UTF-8 CSV; date in first column, then ticker columns."},
                "risk_level": {"type": "number", "example": 0.18, "description": "Annualized volatility as a decimal. 0.18 is 18%."},
                "max_weight": {"type": "number", "example": 0.15, "description": "Maximum weight of one asset as a decimal."},
            },
        }}},
    },
}


def error(status: int, code: str, detail: str, **extra: float) -> JSONResponse:
    return JSONResponse({"code": code, "detail": detail, **extra}, status_code=status, headers=HEADERS)


@asynccontextmanager
async def bounded_form(request: Request) -> AsyncIterator[FormData]:
    # Bound actual bytes before multipart parsing, even without Content-Length.
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
        except ValueError as exc:
            raise HTTPException(400, "Invalid Content-Length.") from exc
        if length < 0:
            raise HTTPException(400, "Invalid Content-Length.")
        if length > MAX_REQUEST:
            raise HTTPException(413, "Multipart request is too large.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_REQUEST:
            raise HTTPException(413, "Multipart request is too large.")
        payload.extend(chunk)

    async def receive():
        return {"type": "http.request", "body": bytes(payload), "more_body": False}

    replay = Request(request.scope, receive=receive)
    async with replay.form(max_files=1, max_fields=2, max_part_size=1024) as fields:
        yield fields


def solve_csv(csv_bytes: bytes, risk_level: float, max_weight: float) -> dict[str, float]:
    tickers, observations = read_returns(csv_bytes)
    weights = optimize(observations, risk_level, max_weight)
    return {ticker: float(weight) for ticker, weight in zip(tickers, weights, strict=True)}


app = FastAPI(title="Portfolio Optimizer", version="1.0.0",
              description="Technical exercise: maximize estimated return with an annual volatility cap. Educational, not investment advice. Uploaded files are not retained.")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return FileResponse(ROOT / "public" / "index.html", media_type="text/html", headers=HEADERS)


@app.get("/sample.csv", include_in_schema=False)
def sample():
    return FileResponse(ROOT / "public" / "sample.csv", filename="sample.csv", media_type="text/csv", headers=HEADERS)


@app.get("/source.zip", include_in_schema=False)
def source():
    # Deployments can ship the prepared ZIP. A new checkout can build that same
    # archive from a fixed list, never from request paths or working-tree secrets.
    packaged = ROOT / "public" / "source.zip"
    if packaged.is_file():
        return FileResponse(packaged, filename="fintual-portfolio-source.zip", media_type="application/zip", headers=HEADERS)
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as z:
        for entry in SOURCE_FILES:
            z.write(ROOT / entry, entry)
    return Response(data.getvalue(), media_type="application/zip",
                    headers={**HEADERS, "Content-Disposition": 'attachment; filename="fintual-portfolio-source.zip"'})


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.post("/optimize-portfolio", openapi_extra=FORM_SCHEMA,
          responses={400: {"description": "Malformed multipart form"}, 413: {"description": "Upload too large"},
                     415: {"description": "Expected multipart/form-data"}, 422: {"description": "Invalid or infeasible request"},
                     503: {"description": "No verified solution returned"}},
          response_model=dict[str, dict[str, float]])
async def optimize_portfolio(request: Request):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        return error(415, "invalid_media_type", "Use multipart/form-data.")
    try:
        async with bounded_form(request) as form:
            if sorted(k for k, _ in form.multi_items()) != ["file", "max_weight", "risk_level"]:
                return error(422, "invalid_form", "Send file, risk_level and max_weight exactly once.")
            file = form.get("file")
            if not isinstance(file, UploadFile):
                return error(422, "invalid_file", "The file field must be a file upload.")
            try:
                raw_risk, raw_cap = form["risk_level"], form["max_weight"]
                if not isinstance(raw_risk, str) or not isinstance(raw_cap, str):
                    raise ValueError("Not text")
                risk_level, max_weight = float(raw_risk), float(raw_cap)
                if not isfinite(risk_level) or not isfinite(max_weight):
                    raise ValueError("Not finite")
            except (ValueError, TypeError, OverflowError):
                return error(422, "invalid_parameters", "risk_level and max_weight must be finite decimal numbers.")
            raw = await file.read(MAX_CSV + 1)
            if len(raw) > MAX_CSV:
                return error(413, "file_too_large", "The CSV file is too large.")
        weights = await run_in_threadpool(solve_csv, raw, risk_level, max_weight)
        return JSONResponse({"optimal_portfolio": weights}, headers=HEADERS)
    except ClientDisconnect:
        return error(400, "incomplete_upload", "The upload ended before the request completed.")
    except DomainError as exc:
        return error(503 if exc.code == "solver_failed" else 422, exc.code, exc.detail, **exc.details)
    except HTTPException as exc:
        return error(exc.status_code, "request_too_large" if exc.status_code == 413 else "invalid_form",
                     "Upload exceeds the allowed size." if exc.status_code == 413 else "Invalid multipart request.")

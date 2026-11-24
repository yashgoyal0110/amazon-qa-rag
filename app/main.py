"""Web app + REST API for the customer-question assistant (M5).

Run:  uvicorn app.main:app --port 8000      then open http://localhost:8000
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ragqa.config import FINAL_CONFIG, GENERATOR_MODEL, JUDGE_MODEL

from .service import MAX_QUESTION_CHARS, QAService

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Amazon Product Q&A (RAG)", version="1.0")
service = QAService()


class AskRequest(BaseModel):
    asin: str = Field(..., examples=["6073894996"])
    question: str = Field(..., examples=["Can it charge an iPad?"])
    strategy: str = Field("S3", pattern="^S[0-3]$")


class FeedbackRequest(BaseModel):
    request_id: str
    helpful: bool


def validate(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(422, "Please type a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(422, f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
    if req.asin not in service.products:
        raise HTTPException(404, "Unknown product ID.")
    return question


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    service.log_error(request.url.path, exc.status_code, exc.detail)
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    service.log_error(request.url.path, 422, "invalid request body")
    return JSONResponse({"error": "Invalid request. Expected JSON with 'asin', 'question' and optional 'strategy' (S0-S3)."},
                        status_code=422)


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/monitor")
def monitor_page():
    return FileResponse(STATIC / "monitor.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "generator": GENERATOR_MODEL, "judge": JUDGE_MODEL,
            "products": len(service.products), "config": FINAL_CONFIG.as_dict()}


@app.get("/api/products")
def products(q: str = "", limit: int = 20):
    return service.search_products(q, min(limit, 50))


@app.get("/api/products/{asin}")
def product(asin: str):
    if asin not in service.products:
        raise HTTPException(404, "Unknown product ID.")
    return service.products[asin]


@app.post("/api/ask")
def ask(req: AskRequest, request: Request):
    question = validate(req)
    if not service.check_rate_limit(request.client.host if request.client else "local"):
        raise HTTPException(429, "Too many questions in a minute. Please wait a moment.")
    return service.ask(req.asin, question, req.strategy)


@app.post("/api/compare")
def compare(req: AskRequest, request: Request):
    """Answer the same question with all four strategies side by side (used in the live demo)."""
    question = validate(req)
    if not service.check_rate_limit(request.client.host if request.client else "local"):
        raise HTTPException(429, "Too many questions in a minute. Please wait a moment.")
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(lambda s: service.ask(req.asin, question, s), ["S0", "S1", "S2", "S3"]))
    return {r["strategy"]: r for r in results}


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    service.feedback(req.request_id, req.helpful)
    return {"ok": True}


@app.get("/api/metrics")
def metrics():
    return service.metrics()

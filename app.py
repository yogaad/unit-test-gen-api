"""unit-test-gen-api — generate unit tests for a code snippet with an LLM.

POST /generate takes source code, its language and an optional test
framework, and returns generated test code plus notes.

The LLM call goes to any OpenAI-compatible chat API (OpenRouter by
default). Configuration via environment:

    LLM_BASE_URL  default https://openrouter.ai/api/v1
    LLM_API_KEY   required, otherwise /generate answers 503
    LLM_MODEL     default openrouter/free
"""

import json
import os
import urllib.error
import urllib.request
from typing import List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

SERVICE = "unit-test-gen-api"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
MAX_CODE_CHARS = 12000

DEFAULT_FRAMEWORKS = {
    "python": "pytest",
    "javascript": "jest",
    "typescript": "jest",
    "go": "testing",
    "java": "junit",
    "rust": "cargo test",
    "php": "phpunit",
    "ruby": "rspec",
    "c#": "xunit",
    "csharp": "xunit",
}

app = FastAPI(title=SERVICE, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- errors
def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    msg = first.get("msg", "Invalid input")
    return error_response(422, f"{loc}: {msg}" if loc else msg)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return error_response(exc.status_code, str(exc.detail))


# ---------------------------------------------------------------- models
class GenerateRequest(BaseModel):
    code: str = Field(..., min_length=1)
    language: str = Field(..., min_length=1)
    framework: Optional[str] = None


class GenerateResponse(BaseModel):
    tests: str
    framework: str
    notes: List[str]
    truncated: bool = False


# ---------------------------------------------------------------- LLM
def llm_api_key_missing() -> Optional[JSONResponse]:
    if os.getenv("LLM_API_KEY", "").strip():
        return None
    return error_response(
        503,
        "LLM_API_KEY is not set. Set the LLM_API_KEY environment variable "
        "(and optionally LLM_BASE_URL / LLM_MODEL) and restart the service. "
        "Example: LLM_API_KEY=sk-... uvicorn app:app --port 8000",
    )


def llm_chat(system: str, user: str):
    """Call an OpenAI-compatible /chat/completions endpoint via urllib.

    Returns (content, None) on success or (None, JSONResponse) on failure.
    """
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    api_key = os.getenv("LLM_API_KEY", "")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200] if exc.fp else ""
        return None, error_response(502, f"LLM upstream returned HTTP {exc.code}: {body}")
    except Exception as exc:  # network errors, timeouts, bad JSON, ...
        return None, error_response(502, f"LLM upstream unreachable: {exc}")
    try:
        return data["choices"][0]["message"]["content"], None
    except (KeyError, IndexError, TypeError):
        return None, error_response(502, "LLM upstream returned an unexpected response shape")


def parse_json_object(content: str):
    """Best-effort extraction of a JSON object from an LLM reply."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(text[start : end + 1])
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                return None
    return None


# ---------------------------------------------------------------- routes
@app.get("/")
def root():
    return {
        "service": SERVICE,
        "description": "Generate unit tests for a code snippet with an LLM.",
        "endpoints": {
            "GET /": "Service info",
            "GET /health": "Health check",
            "POST /generate": "Generate tests {code, language, framework?}",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": SERVICE}


@app.post("/generate")
def generate(payload: GenerateRequest):
    missing = llm_api_key_missing()
    if missing is not None:
        return missing

    code = payload.code
    truncated = False
    if len(code) > MAX_CODE_CHARS:
        code = code[:MAX_CODE_CHARS] + "\n... [code truncated]"
        truncated = True

    language = payload.language.strip()
    framework = (payload.framework or "").strip() or DEFAULT_FRAMEWORKS.get(
        language.lower(), "the standard test framework"
    )

    system = (
        "You are an expert test engineer. Write focused unit tests for the "
        "given code using the requested framework. Cover the happy path, "
        "edge cases, and error cases. Respond with ONLY a JSON object with "
        "these keys: tests (string with the full test file content), "
        "framework (string), notes (array of short strings: assumptions, "
        "things left untested, setup hints). No markdown, no extra keys."
    )
    user = f"Language: {language}\nFramework: {framework}\n\nCode under test:\n{code}"
    content, failure = llm_chat(system, user)
    if failure is not None:
        return failure

    parsed = parse_json_object(content)
    if parsed is None:
        return error_response(502, "LLM did not return valid JSON")
    notes = parsed.get("notes") or []
    if isinstance(notes, str):
        notes = [notes]
    return GenerateResponse(
        tests=str(parsed.get("tests", "")).strip(),
        framework=str(parsed.get("framework", framework)).strip() or framework,
        notes=[str(n) for n in notes],
        truncated=truncated,
    )
